// The clouds' density as the frames make it (src/render/clouds/BrickMap.zig): cubes
// of bricks about the camera, the cascades, each with bricks twice the edge of the one
// before's and as many an axis, so that each lies inside the next, its box made of
// whole groups of the next one's bricks; a point reads the finest cascade that holds
// it and no other. A brick is all air, all cloud, or, where
// a cloud's surface may cross it, a block of voxels in the pool, which
// modes/cloud_bricks.slang's kernels mark and fill.

module brick_map;

import clouds.bench_frame;
import clouds.sphere_pool;
import common.constants;
import common.rng;
import shared.bindings;
import shared.uniforms;

public ConstantBuffer<BrickMapUniforms> bricks;
// Per brick, cascade by cascade: its BRICK_* flags; from BRICK_MEAN_SHIFT up its
// voxels' mean density, in BRICK_MEAN_STEPS steps; and from BRICK_SLOT_SHIFT up one
// more than its slot in the pool, zero for none.
public StructuredBuffer<uint> brick_table;
// Per group of GROUP_BRICKS bricks an axis, cascade by cascade, whether any holds
// cloud.
public StructuredBuffer<uint> brick_groups;
// Per group of 8x8x8 bricks: 16 uints (512 bits, 64 B), bit = 1 iff that brick holds a slot.
public StructuredBuffer<uint> brick_occ;
// Per cascade, the rows of its bricks that hold cloud: the lowest, and one past the
// highest; none where the first is not below the second.
public StructuredBuffer<uint> brick_rows;
// The pool. A slot holds the root of the density at the corners of its brick's voxels,
// BRICK_SAMPLES an axis, so that a filtered read anywhere in a brick stays in its slot
// and two bricks agree on the face they share.
public Texture3D<float> brick_voxels;
// Per slot, the most a read of the density anywhere in its brick gives
// (modes/cloud_bricks.slang's `bound_bricks`): made in the frames whose kernels track
// collisions, which alone read it.
public StructuredBuffer<float> brick_bounds;
// The sphere light at the bricks' slots (modes/cloud_light.slang), LIGHT_SAMPLES an
// axis from a brick's lowest corner to its highest: x the sun's fluence per unit of
// its irradiance, yzw the sky's.
public Texture3D<float4> brick_light;
// At the same nodes where the light network lights them (clouds/light_network.slang):
// x the transport optical depth towards the sun, y how fast the scattered sun x of
// `brick_light` falls with it there, as the fraction of itself per unit.
public Texture3D<float2> brick_falloff;
// The clouds' shadows on the air (modes/cloud_sun.slang's `trace_lines`): per cascade,
// lines along the sun's direction SHADOW_LINE_RAYS rays of its lattice apart, holding at
// SHADOW_SLICES places along the clouds' heights:
// x the exact sun beam through the rescaled medium (for cloud pyramid solid bricks), and
// y the distance-faded air/ground beam (softening past clouds via penumbra and scatter);
// along z the cascades' slices one after another, then one cirrus plane per cascade.
public Texture3D<float2> sun_shadows;
// The lowest and highest the clouds reach, as `cloud_band` finds them.
public StructuredBuffer<float> sun_shadow_band;
// Per slot, its brick's mean density, as `fill_bricks` last filled it; and the mean of
// the sun's beam through the rescaled medium over the brick, as modes/cloud_sun.slang's
// `sunlit_bricks` made it this frame.
public StructuredBuffer<float> brick_means;
public StructuredBuffer<float> brick_sunlit;
// Per slot (modes/cloud_sun.slang's `trace_lines`), a block of its cascade's lines along
// the sun, TRACE_SPACING rays of the sun's lattice apart, the TRACE_LINES along each axis
// from the first below the brick's shadow, and per line the optical depth to the sun at
// the medium's full extinction at TRACE_DEPTHS even distances along the sun, from the
// brick's corner nearest the sun to its farthest, the same for every line, a line that
// misses the brick holding its own where it passes the brick's neighbours and its nearest
// crossing line's elsewhere.
public Texture3D<float> brick_traced;
// Per cascade, a texel to a traced line: its whole optical depth.
public Texture2DArray<float> traced_lines;
// The clouds' density, and their density times the sun's beam through the rescaled
// medium, each blurred at every scale (modes/cloud_bricks.slang's `base_pyramid`,
// `cover_pyramid` and `halve_pyramid`): the air, which scatters nothing, weighs nothing
// in a box's light. Per cascade a grid of its bricks' means, a solid brick's beam the
// shadows on the air's at its middle, the cells the cascade before covers
// taken from that one's, then each grid halved level by level down to one cell. Level
// `l` of cascade `c` lies from x = 2 * side - (2 * side >> l) and z = c * side, `side`
// the bricks along a cascade's axis.
public Texture3D<float2> brick_pyramid;

public static const uint BRICK_VOXELS = 8;
public static const uint BRICK_SAMPLES = BRICK_VOXELS + 1;
public static const uint GROUP_BRICKS = 8;
public static const uint LIGHT_SAMPLES = 3;
// The traced lines' spacing in rays of the sun's lattice, a slot's lines along each axis
// and its depths along each line: lines two voxels apart cover a brick's shadow, at most
// BRICK_VOXELS·sqrt(2) across, from the one below it.
public static const uint TRACE_SPACING = 2;
public static const uint TRACE_LINES = 9;
public static const uint TRACE_DEPTHS = 5;
// Z stride per slot in `brick_traced` (kept at 8 to stay aligned with 3D block-linear tiles).
public static const uint TRACE_DEPTH_STRIDE = 8;

// Per-cascade sun-ray spacing and per-slot block dimensions: cascade 0 stays at full
// 2x2-voxel resolution; outer cascades coarsen horizontally to 4 voxels, and vertically to
// 4 voxels once the sun is clear of the horizon (flag bit 0 in `asuint(bricks.texel.w)`).
public uint2 trace_spacing2(uint cascade)
{
    if (cascade == 0)
        return uint2(TRACE_SPACING, TRACE_SPACING);
    return (asuint(bricks.texel.w) & 1u) != 0 ? uint2(4u, 4u) : uint2(4u, 2u);
}

public uint2 trace_lines2(uint cascade)
{
    if (cascade == 0)
        return uint2(TRACE_LINES, TRACE_LINES);
    return (asuint(bricks.texel.w) & 1u) != 0 ? uint2(6u, 6u) : uint2(6u, 9u);
}
// The optical depth past which a point's walk to the sun stops: its beam is gone.
public static const float BEAM_DEPTH_MAX = 64.0;
// A line of shadows a brick's edge from the next, and sixteen places along each: the
// shadows' resolution, the air's light being far smoother than the clouds'.
public static const uint SHADOW_LINE_RAYS = BRICK_VOXELS;
public static const uint SHADOW_SLICES = 16;
// A cloud's surface may cross the brick.
public static const uint BRICK_SURFACE = 1u << 0;
// The brick is all cloud: it lies inside a sphere whatever the billows do, or its
// voxels all came out so.
public static const uint BRICK_SOLID = 1u << 1;
public static const uint BRICK_CLAIMED = 1u << 2;
public static const uint BRICK_MEAN_SHIFT = 3;
public static const uint BRICK_MEAN_STEPS = 31;
public static const uint BRICK_SLOT_SHIFT = 8;
// `brick_groups` bit flags per 8x8x8 group:
// - GROUP_OCCUPIED: built and holds at least one cloud brick.
// - GROUP_PENDING: invalidated/marked bricks waiting for per-frame fill budget;
//   readers fall back to cascade + 1 so no holes appear.
// - GROUP_THIS_FRAME: claimed this frame (for shared far-face reads & review skip).
public static const uint GROUP_OCCUPIED = 1u << 0;
public static const uint GROUP_PENDING = 1u << 1;
public static const uint GROUP_THIS_FRAME = 1u << 2;

public float brick_edge(uint cascade)
{
    return bricks.corners[cascade].w;
}

public uint cascade_bricks_count()
{
    return bricks.extent.x * bricks.extent.y * bricks.extent.z;
}

public uint brick_cascade(uint index)
{
    return index / cascade_bricks_count();
}

public uint3 brick_place(uint index)
{
    uint3 ext = bricks.extent.xyz;
    uint cascade = index / (ext.x * ext.y * ext.z);
    uint3 raw = uint3(index % ext.x, (index / ext.x) % ext.y, (index / (ext.x * ext.y)) % ext.z);
    return (raw - bricks.origins[cascade].xyz) & (ext - 1u);
}

public uint brick_index(uint cascade, uint3 brick)
{
    uint3 ext = bricks.extent.xyz;
    uint3 wrapped = (brick + bricks.origins[cascade].xyz) & (ext - 1u);
    return ((cascade * ext.z + wrapped.z) * ext.y + wrapped.y) * ext.x + wrapped.x;
}

public uint3 group_place(uint index)
{
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint cascade = index / (g.x * g.y * g.z);
    uint3 raw = uint3(index % g.x, (index / g.x) % g.y, (index / (g.x * g.y)) % g.z);
    uint3 g_orig = bricks.origins[cascade].xyz / GROUP_BRICKS;
    return (raw - g_orig) & (g - 1u);
}

public uint group_index(uint cascade, uint3 group)
{
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint3 g_orig = bricks.origins[cascade].xyz / GROUP_BRICKS;
    uint3 wrapped = (group + g_orig) & (g - 1u);
    return ((cascade * g.z + wrapped.z) * g.y + wrapped.y) * g.x + wrapped.x;
}

public uint brick_occ_word(uint cascade, uint3 brick)
{
    uint g = group_index(cascade, brick / GROUP_BRICKS);
    uint3 loc = brick & (GROUP_BRICKS - 1u);
    return (g << 4) + (loc.z << 1) + (loc.y >> 2);
}

public uint brick_occ_bit(uint3 brick)
{
    return ((brick.y & 3u) << 3) | (brick.x & 7u);
}

// Where a slot lies in the pools, in slots along each axis.
public uint3 slot_place(uint slot)
{
    uint side = bricks.size.w;
    if ((side & (side - 1u)) == 0u)
    {
        uint shift = firstbithigh(side);
        uint mask = side - 1u;
        return uint3(slot & mask, (slot >> shift) & mask, slot >> (2u * shift));
    }
    return uint3(slot % side, slot / side % side, slot / (side * side));
}

// A slot's first texel in the voxels' pool.
public uint3 slot_texel(uint slot)
{
    return BRICK_SAMPLES * slot_place(slot);
}

// A slot's first texel in the light's pool.
public uint3 light_texel(uint slot)
{
    return LIGHT_SAMPLES * slot_place(slot);
}

// Where `pos` lies in `cascade`'s lattice of the sun's rays, in rays.
public float2 sun_ray(uint cascade, float3 pos)
{
    float3 from = pos - bricks.corners[cascade].xyz;
    float2 across = float2(dot(from, bricks.sun_across[0].xyz), dot(from, bricks.sun_across[1].xyz));
    return across * (float(BRICK_VOXELS) / brick_edge(cascade)) + bricks.sun_corners[cascade].xy;
}

// How far along the unit `sun` from `pos` the sun plane of the brick of edge `edge`
// at `low` lies.
public float sun_plane(float3 pos, float3 sun, float3 low, float edge)
{
    return dot(low + select(sun > 0.0, float3(edge), float3(0.0)) - pos, sun);
}

// The first of the traced lines a brick at `low` in `cascade` holds, along each axis, in
// lines.
public int2 traced_first(uint cascade, float3 low)
{
    float3 x = min(bricks.sun_across[0].xyz, 0.0);
    float3 y = min(bricks.sun_across[1].xyz, 0.0);
    float2 least = sun_ray(cascade, low) + float(BRICK_VOXELS) * float2(x.x + x.y + x.z, y.x + y.y + y.z);
    return int2(floor(least / float2(trace_spacing2(cascade))));
}

// A point of the line that is `ray` of `cascade`'s lattice.
public float3 sun_ray_point(uint cascade, float2 ray)
{
    float2 across = (ray - bricks.sun_corners[cascade].xy) * (brick_edge(cascade) / float(BRICK_VOXELS));
    return bricks.corners[cascade].xyz + across.x * bricks.sun_across[0].xyz + across.y * bricks.sun_across[1].xyz;
}

// Whether the ball about the brick at `low`, of edge `edge`, reaches into the camera's
// frustum: whether a ray from the camera may cross the brick.
public bool brick_seen(float3 low, float edge)
{
    float3 from = low + 0.5 * edge - camera_bench();
    float radius = 0.5 * sqrt(3.0) * edge;
    float ahead = dot(from, frame.camera_forward.xyz);
    // The tangents of the frustum's half angles across and up.
    float2 half = frame.camera_forward.w * float2(frame.camera_right.w, 1.0);
    float2 aside = abs(float2(dot(from, frame.camera_right.xyz), dot(from, frame.camera_up.xyz)));
    // A side plane's unit normal makes the ball's radius this much more aside.
    return all(aside <= ahead * half + radius * sqrt(1.0 + half * half));
}

public bool cascade_holds(uint cascade, float3 pos)
{
    float3 local = pos - bricks.corners[cascade].xyz;
    return all(local >= 0.0 && local < brick_edge(cascade) * float3(bricks.extent.xyz));
}

// Whether `pos` lies inside a group of `cascade` whose bricks are still waiting for
// per-frame fill budget (so readers should fall back to `cascade + 1`).
public bool group_pending(uint cascade, float3 pos)
{
    float3 local = pos - bricks.corners[cascade].xyz;
    float edge = brick_edge(cascade);
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    uint3 group = min(uint3(max(local / (edge * float(GROUP_BRICKS)), 0.0)), g - 1);
    return (brick_groups[group_index(cascade, group)] & GROUP_PENDING) != 0;
}

// The finest cascade >= `min_c` that holds `pos` with built bricks, or the cascades'
// count where none does, found from `near`. Groups marked GROUP_PENDING transparently
// fall back to the next coarser cascade.
public uint cascade_of_min(float3 pos, uint near, uint min_c)
{
    uint cascade = clamp(near, min_c, bricks.size.y - 1);
    while (cascade > min_c && cascade_holds(cascade - 1, pos))
        cascade--;
    while (cascade < bricks.size.y && !cascade_holds(cascade, pos))
        cascade++;
    while (cascade + 1 < bricks.size.y && group_pending(cascade, pos))
    {
        cascade++;
        while (cascade < bricks.size.y && !cascade_holds(cascade, pos))
            cascade++;
    }
    return cascade;
}

public uint cascade_of(float3 pos, uint near)
{
    return cascade_of_min(pos, near, 0);
}

// The word of `cascade`'s brick `brick`: none where its row holds no cloud or its group
// no brick, whose table entries are left as they were.
public uint brick_word(uint cascade, uint3 brick)
{
    uint2 rows = uint2(brick_rows[2 * cascade], brick_rows[2 * cascade + 1]);
    bool cloudy = brick.y >= rows.x && brick.y < rows.y;
    return cloudy && (brick_groups[group_index(cascade, brick / GROUP_BRICKS)] & GROUP_OCCUPIED) != 0 ? brick_table[brick_index(cascade, brick)] : 0;
}

// Where the ray leaves the box it is in; from outside it, where the ray first crosses
// a plane of the faces it heads for.
public float box_exit(float3 pos, float3 dir, float3 inverse, float3 low, float3 high)
{
    float3 t = select(crosses(dir), (select(dir > 0.0, high, low) - pos) * inverse, float3(FLOAT_MAX));
    return min(min(t.x, t.y), t.z);
}

// Where the ray enters the box, or FLOAT_MAX for a miss.
public float box_entry(float3 pos, float3 dir, float3 inverse, float3 low, float3 high)
{
    float3 a = (low - pos) * inverse;
    float3 b = (high - pos) * inverse;
    bool3 between = pos >= low && pos < high;
    float3 near = select(crosses(dir), min(a, b), select(between, float3(-FLOAT_MAX), float3(FLOAT_MAX)));
    float3 far = select(crosses(dir), max(a, b), float3(FLOAT_MAX));
    float entry = max(max(near.x, near.y), near.z);
    return entry < min(min(far.x, far.y), far.z) ? entry : FLOAT_MAX;
}

// A stretch's first point is read this far in, in the first cascade's bricks' edges,
// so that it falls in the brick the ray enters and not, by rounding, in the one it
// leaves.
static const float WALK_NUDGE = 1e-3;
// Or, where the ray's point is rounded by more than that, this many units in the last
// place of the largest of the walk's coordinates and its distance along the ray: the
// point is a product and a sum away from them, and the brick's place a subtraction.
static const float WALK_NUDGE_ULPS = 8.0;
static const float FLOAT_EPSILON = 1.192092896e-7;
// A walk gives up after this many stretches: far more than a ray across every cascade
// takes.
static const uint WALK_STRETCHES_MAX = 4096;

// A ray's walk through the cascades from `start` on: stretch by stretch, [start,
// stop), each within one brick, of table word `word`, or through air: a group of
// bricks that holds no cloud, or what of a cascade lies above or below the rows of
// its bricks that do. It ends where the ray leaves the last cascade. From brick to
// brick of one group it steps as Amanatides and Woo 1987 do; anywhere else it finds
// its place again from the point it has reached.
public struct BrickWalk
{
    public float start;
    public float stop;
    public uint word;
    public uint cascade;
    uint min_cascade;
    // The brick's lowest corner.
    float3 low;
    float3 pos;
    float3 dir;
    float3 inverse;
    uint left;
    // While the walk steps from brick to brick: the brick, the way it steps along each
    // axis, where the ray next crosses a brick's face on each, and how far apart
    // those crossings lie.
    bool stepping;
    int3 brick;
    int3 step;
    float3 next;
    float3 apart;

    // `near` is a cascade taken to be near where the walk starts; `min_c` prevents the
    // walk from descending into finer cascades (used by `trace_lines` so coarser bricks
    // covered by finer cascades still receive exact sun optical depths).
    public __init(float3 pos, float3 dir, float start, uint near, uint min_c = 0)
    {
        this.pos = pos;
        this.dir = dir;
        inverse = safe_inverse(dir);
        low = 0.0;
        cascade = near;
        min_cascade = min_c;
        left = WALK_STRETCHES_MAX;
        stepping = false;
        brick = 0;
        step = select(crosses(dir), int3(sign(dir)), int3(0));
        next = 0.0;
        apart = 0.0;
        enter(start);
    }

    // The stretch of `cascade`'s brick that holds `at`, `cascade` the finest that does,
    // for reads at `at` alone: no walk goes on from it, though one may start from it.
    public __init(float3 at, uint cascade)
    {
        pos = at;
        dir = 0.0;
        inverse = 0.0;
        start = 0.0;
        stop = 0.0;
        left = 1;
        stepping = false;
        step = 0;
        next = 0.0;
        apart = 0.0;
        this.cascade = cascade;
        min_cascade = 0;
        float edge = brick_edge(cascade);
        float3 corner = bricks.corners[cascade].xyz;
        brick = int3(min(uint3((at - corner) / edge), bricks.extent.xyz - 1));
        word = brick_word(cascade, uint3(brick));
        low = corner + float3(brick) * edge;
    }

    // A walk along `dir` from `pos`, a point of the brick `from` is at and not air:
    // it starts in that brick with no search for its place.
    public __init(BrickWalk from, float3 pos, float3 dir)
    {
        this = from;
        this.pos = pos;
        this.dir = dir;
        inverse = safe_inverse(dir);
        left = WALK_STRETCHES_MAX;
        step = select(crosses(dir), int3(sign(dir)), int3(0));
        start = 0.0;
        step_from(brick_edge(cascade), 0.0);
    }

    public bool active()
    {
        return left > 0;
    }

    // Has the walk step from brick to brick from the brick at `low`, of edge `edge`,
    // its stretch there ending no sooner than `least`.
    [mutating]
    void step_from(float edge, float least)
    {
        next = select(crosses(dir), (low + select(dir > 0.0, float3(edge), float3(0.0)) - pos) * inverse, float3(FLOAT_MAX));
        apart = select(crosses(dir), abs(edge * inverse), float3(FLOAT_MAX));
        stop = max(min(min(next.x, next.y), next.z), least);
        stepping = true;
    }

    [mutating]
    public void advance()
    {
        if (!stepping)
        {
            enter(stop);
            return;
        }
        uint axis = next.x < next.y ? (next.x < next.z ? 0 : 2) : (next.y < next.z ? 1 : 2);
        // Masked, not indexed by `axis`, which would put the walk in local memory.
        bool3 moved = axis == uint3(0, 1, 2);
        int3 from = brick;
        brick += select(moved, step, int3(0));
        next += select(moved, apart, float3(0.0));
        // Out of the group, or of the cascade: a brick before the first wraps past
        // the last.
        if (any(uint3(brick) / GROUP_BRICKS != uint3(from) / GROUP_BRICKS))
        {
            enter(stop);
            return;
        }
        left--;
        start = stop;
        stop = min(min(next.x, next.y), next.z);
        word = brick_table[brick_index(cascade, uint3(brick))];
        low = bricks.corners[cascade].xyz + float3(brick) * brick_edge(cascade);
    }

    [mutating]
    void enter(float t)
    {
        start = t;
        stop = t;
        word = 0;
        stepping = false;
        float3 far = abs(pos);
        float probe = t + max(WALK_NUDGE * bricks.edge.x, WALK_NUDGE_ULPS * FLOAT_EPSILON * (max(far.x, max(far.y, far.z)) + abs(t)));
        // A face the ray grazes lies little nearer along the ray than across it, less
        // than its point is rounded by: the point is moved past it along each axis the
        // ray heads along as well, by units in the last place of the largest a corner
        // of any cascade may lie at, which the brick's place is found against.
        float3 at = pos + probe * dir;
        float3 outer = bricks.corners[bricks.size.y - 1].xyz;
        float3 largest = max(max(abs(outer), abs(outer + brick_edge(bricks.size.y - 1) * float3(bricks.extent.xyz))), abs(at));
        at += float3(step) * WALK_NUDGE_ULPS * FLOAT_EPSILON * largest;
        cascade = cascade_of_min(at, cascade, min_cascade);
        left = cascade < bricks.size.y ? left - 1 : 0;
        if (left == 0)
            return;
        float edge = brick_edge(cascade);
        float3 corner = bricks.corners[cascade].xyz;
        brick = int3(min(uint3((at - corner) / edge), bricks.extent.xyz - 1));
        uint3 group = uint3(brick) / GROUP_BRICKS;
        uint2 rows = uint2(brick_rows[2 * cascade], brick_rows[2 * cascade + 1]);
        bool cloudy = uint(brick.y) >= rows.x && uint(brick.y) < rows.y;
        float3 group_low = corner + float3(group) * (edge * float(GROUP_BRICKS));
        float group_exit = box_exit(pos, dir, inverse, group_low, group_low + edge * float(GROUP_BRICKS));
        // Nearest distance along the ray where a finer cascade >= min_cascade either
        // starts (box entry) or exits a GROUP_PENDING fallback group so we drop back
        // into the finer cascade at the exact group boundary without overshooting.
        float inner_limit = FLOAT_MAX;
        if (cascade > min_cascade)
        {
            for (uint fc = cascade; fc > min_cascade; )
            {
                fc--;
                float fc_edge = brick_edge(fc);
                float3 fc_corner = bricks.corners[fc].xyz;
                if (cascade_holds(fc, at))
                {
                    float fg_edge = fc_edge * float(GROUP_BRICKS);
                    uint3 g_dim = bricks.extent.xyz / GROUP_BRICKS;
                    uint3 fg = min(uint3(max((at - fc_corner) / fg_edge, 0.0)), g_dim - 1);
                    float3 fg_low = fc_corner + float3(fg) * fg_edge;
                    inner_limit = min(inner_limit, box_exit(pos, dir, inverse, fg_low, fg_low + fg_edge));
                }
                else
                {
                    float entry = box_entry(pos, dir, inverse, fc_corner, fc_corner + fc_edge * float3(bricks.extent.xyz));
                    if (entry > t)
                        inner_limit = min(inner_limit, entry);
                    break;
                }
            }
        }
        if (cloudy && (brick_groups[group_index(cascade, group)] & GROUP_OCCUPIED) != 0)
        {
            word = brick_table[brick_index(cascade, uint3(brick))];
            low = corner + float3(brick) * edge;
            step_from(edge, probe);
            if (inner_limit < group_exit)
            {
                stop = max(min(stop, inner_limit), probe);
                stepping = false;
            }
            return;
        }
        if (cloudy)
        {
            stop = group_exit;
        }
        else
        {
            // Air as far as the rows that hold cloud, where the ray heads for them, or
            // out of the cascade.
            stop = box_exit(pos, dir, inverse, corner, corner + edge * float3(bricks.extent.xyz));
            float towards = corner.y + edge * float(uint(brick.y) < rows.x ? rows.x : rows.y);
            float entry = (towards - pos.y) * inverse.y;
            stop = rows.x < rows.y && crosses(dir).y && entry > t ? min(stop, entry) : stop;
        }
        stop = min(stop, inner_limit);
        stop = max(stop, probe);
    }

    public bool solid()
    {
        return (word & BRICK_SOLID) != 0;
    }

    // The stretch's brick, where its word is not zero.
    public uint3 place()
    {
        return uint3(brick);
    }

    public bool air()
    {
        return !solid() && (word >> BRICK_SLOT_SHIFT) == 0;
    }

    // The most `density` gives anywhere in the stretch's brick: none in air.
    public float bound()
    {
        if (solid())
            return 1.0;
        uint slot = word >> BRICK_SLOT_SHIFT;
        return slot == 0 ? 0.0 : brick_bounds[slot - 1];
    }

    // The mean density of the stretch's brick.
    public float mean()
    {
        return solid() ? 1.0 : float((word >> BRICK_MEAN_SHIFT) & BRICK_MEAN_STEPS) / float(BRICK_MEAN_STEPS);
    }

    // The edge of a voxel of the stretch's cascade.
    public float voxel()
    {
        return brick_edge(cascade) / float(BRICK_VOXELS);
    }

    // The sphere light at `at`, a point of a stretch that is not air; none where the
    // stretch's brick has no slot.
    public float4 light(float3 at)
    {
        uint slot = word >> BRICK_SLOT_SHIFT;
        if (slot == 0)
            return 0.0;
        uint side = bricks.size.w;
        float3 texels = float(LIGHT_SAMPLES) * float3(side, side, bricks.size.z / (side * side));
        float3 within = saturate((at - low) / brick_edge(cascade)) * float(LIGHT_SAMPLES - 1);
        return brick_light.SampleLevel(linear_clamp, (float3(light_texel(slot - 1)) + 0.5 + within) / texels, 0.0);
    }

    // The scattered sun at `at`, a point of a stretch that is not air whose transport
    // optical depth towards the sun is `towards`, as the nodes about it hold it, each
    // node's carried from its own depth to the point's at its own `brick_falloff` rate;
    // none where the stretch's brick has no slot. The rate is the network's at the node
    // alone, true only near the node's depth, so the carried light is held to the most
    // any of the nodes holds: it moves light between them, never makes more.
    public float carried_sun(float3 at, float towards, float towards_max)
    {
        uint slot = word >> BRICK_SLOT_SHIFT;
        if (slot == 0)
            return 0.0;
        float3 within = saturate((at - low) / brick_edge(cascade)) * float(LIGHT_SAMPLES - 1);
        float3 below = min(floor(within), float(LIGHT_SAMPLES - 2));
        float3 part = within - below;
        uint3 first = light_texel(slot - 1) + uint3(below);
        float sum = 0.0;
        float most = 0.0;
        for (uint corner = 0; corner < 8; corner++)
        {
            uint3 up = uint3(corner & 1, corner >> 1 & 1, corner >> 2 & 1);
            float3 share = select(up == 1, part, 1.0 - part);
            int4 texel = int4(first + up, 0);
            float2 falloff = brick_falloff.Load(texel);
            float held = brick_light.Load(texel).x;
            sum += share.x * share.y * share.z * held * exp(-falloff.y * (towards - min(falloff.x, towards_max)));
            most = max(most, held);
        }
        return min(sum, most);
    }

    // The density at `at`, a point of a stretch that is not air.
    public float density(float3 at)
    {
        if (solid())
            return 1.0;
        float3 within = saturate((at - low) / brick_edge(cascade)) * float(BRICK_VOXELS);
        float3 texel = float3(slot_texel((word >> BRICK_SLOT_SHIFT) - 1)) + 0.5 + within;
        float root = brick_voxels.SampleLevel(linear_clamp, texel * bricks.texel.xyz, 0.0);
        return root * root;
    }

    // The optical depth of the stretch, not air, as far as `reach` along the ray, at
    // `extinction` per unit density, after a depth of `before`: by steps of a voxel
    // that lengthen as `march_steps` has them, each read `offset` of its length along;
    // and once a step would be as long as a brick, by the brick's mean density with
    // no voxel read.
    public float optical_depth(float reach, float extinction, float before, float offset)
    {
        float span = min(stop, reach) - start;
        if (solid() || STEP_MAJORANT_DEPTH * (1.0 + before) >= extinction * brick_edge(cascade))
            return extinction * mean() * span;
        uint count;
        float dt;
        march_steps(span, extinction, voxel(), FLOAT_MAX, before, 1.0, count, dt);
        float depth = 0.0;
        for (uint i = 0; i < count; i++)
            depth += extinction * density(pos + (start + (float(i) + offset) * dt) * dir) * dt;
        return depth;
    }

    // The optical depth of the walk from its stretch on, as far as `reach` along the
    // ray or to where it leaves the cascades, at `extinction` per unit density, or a
    // value past `depth_max` once it exceeds it: its stretches' `optical_depth`, each
    // read `offset` along its steps.
    [mutating]
    public float depth_ahead(float reach, float extinction, float depth_max, float offset)
    {
        float depth = 0.0;
        for (; active() && start < reach && depth <= depth_max; advance())
        {
            if (!air())
                depth += optical_depth(reach, extinction, depth, offset);
        }
        return depth;
    }

    // The optical depth from `at`, a point of a stretch that is not air, to its
    // brick's sun plane, at `extinction` per unit density, or a value past `depth_max`
    // once it exceeds it: walked, each step read `offset` of its length along.
    public float plane_depth(float3 at, float extinction, float depth_max, float offset)
    {
        float3 sun = frame.sun_direction.xyz;
        BrickWalk towards = BrickWalk(this, at, sun);
        return towards.depth_ahead(sun_plane(at, sun, low, brick_edge(cascade)), extinction, depth_max, offset);
    }

    // The optical depth from `at`, a point of a stretch that is not air, to the sun,
    // at `extinction` per unit density, or a value past `depth_max` once it exceeds
    // it: read from `brick_traced` where the brick has a slot, else walked.
    public float sun_depth(float3 at, float extinction, float depth_max, float offset)
    {
        uint slot = word >> BRICK_SLOT_SHIFT;
        if (slot != 0)
            return traced_depth(at) * extinction / (bench.medium.x * bench.origin.w);
        BrickWalk towards = BrickWalk(this, at, frame.sun_direction.xyz);
        return towards.depth_ahead(FLOAT_MAX, extinction, depth_max, offset);
    }

    // The optical depth from `at`, a point of the stretch's brick, which has a slot, to the
    // sun at the medium's full extinction, from `brick_traced`.
    public float traced_depth(float3 point)
    {
        return traced_depth_of((word >> BRICK_SLOT_SHIFT) - 1, cascade, low, point);
    }

    // The brick's lowest corner.
    public float3 corner()
    {
        return low;
    }
};

// The optical depth from `point` in the brick of `slot` at `low` in `cascade` to the sun
// at the medium's full extinction, from `brick_traced`: between the brick's lines about it,
// at its share of the brick's extent along the sun. A walk that starts on a brick's face
// finds the brick a nudge past it, so `point` is clamped into it.
public float traced_depth_of(uint slot, uint cascade, float3 low, float3 point)
{
    float edge = brick_edge(cascade);
    float3 at = clamp(point, low, low + edge);
    float3 sun = frame.sun_direction.xyz;
    float through = saturate(sun_plane(at, sun, low, edge) / (edge * dot(abs(sun), 1.0)));
    float2 across = clamp(sun_ray(cascade, at) / float2(trace_spacing2(cascade)) - float2(traced_first(cascade, low)), 0.0, float2(trace_lines2(cascade) - 1));
    uint3 place = slot_place(slot);
    uint side = bricks.size.w;
    float3 texels = float3(TRACE_LINES * side, TRACE_LINES * side, TRACE_DEPTH_STRIDE * (bricks.size.z / (side * side)));
    float3 texel = float3(float2(TRACE_LINES * place.xy) + 0.5 + across, float(TRACE_DEPTH_STRIDE * place.z) + 0.5 + through * float(TRACE_DEPTHS - 1));
    return brick_traced.SampleLevel(linear_clamp, texel / texels, 0.0);
}

// The optical depth of the whole of the sun's ray through `at`, between the traced lines
// of `cascade`'s lattice about it.
public float sun_ray_depth(uint cascade, float3 at)
{
    float max_lines = float(bricks.lists.z / TRACE_SPACING);
    uint2 sp = trace_spacing2(cascade);
    float2 side = float2(bricks.lists.z / sp);
    float2 line = clamp(sun_ray(cascade, at) / float2(sp), 0.0, side - 1.0) + 0.5;
    return traced_lines.SampleLevel(linear_clamp, float3(line / max_lines, float(cascade)), 0.0);
}

// `depth_ahead` of the walk from `pos`, near cascade `near`, along `dir`.
public float brick_optical_depth(float3 pos, float3 dir, uint near, float extinction, float reach, float depth_max, float offset)
{
    BrickWalk walk = BrickWalk(pos, dir, 0.0, near);
    return walk.depth_ahead(reach, extinction, depth_max, offset);
}

// The distance from `pos`, near cascade `near`, along `dir` to the ray's first
// collision with the bricks' cloud, at `extinction` per unit density, or a negative
// value for none: delta tracking, a brick's majorant the extinction at its `bound`.
public float brick_collision(float3 pos, float3 dir, uint near, float extinction, inout Rng rng)
{
    for (BrickWalk walk = BrickWalk(pos, dir, 0.0, near); walk.active(); walk.advance())
    {
        float bound = walk.bound();
        if (bound <= 0.0)
            continue;
        float t = walk.start;
        while (true)
        {
            float4 u = rng.next4();
            t -= log(1.0 - u.x) / (bound * extinction);
            if (t >= walk.stop)
                break;
            if (u.y * bound < walk.density(pos + t * dir))
                return t;
        }
    }
    return -1.0;
}

// Below it ratio tracking plays Russian roulette, so that deep rays stop early.
static const float ROULETTE_TRANSMITTANCE = 0.1;

// An unbiased estimate of the transmittance from `pos`, near cascade `near`, along
// `dir` through all the bricks' cloud, by ratio tracking against each brick's `bound`.
public float brick_transmittance(float3 pos, float3 dir, uint near, float extinction, inout Rng rng)
{
    float result = 1.0;
    for (BrickWalk walk = BrickWalk(pos, dir, 0.0, near); walk.active(); walk.advance())
    {
        float bound = walk.bound();
        if (bound <= 0.0)
            continue;
        float t = walk.start;
        while (true)
        {
            float4 u = rng.next4();
            t -= log(1.0 - u.x) / (bound * extinction);
            if (t >= walk.stop)
                break;
            result *= 1.0 - walk.density(pos + t * dir) / bound;
            if (result < ROULETTE_TRANSMITTANCE)
            {
                if (u.y * ROULETTE_TRANSMITTANCE >= result)
                    return 0.0;
                result = ROULETTE_TRANSMITTANCE;
            }
        }
    }
    return result;
}

// The clouds' heights in the bench frame, lowest and highest: every cascade's rows of
// bricks that hold cloud; x > y where none do.
public float2 cloud_band()
{
    float2 band = float2(FLOAT_MAX, -FLOAT_MAX);
    for (uint cascade = 0; cascade < bricks.size.y; cascade++)
    {
        uint2 rows = uint2(brick_rows[2 * cascade], brick_rows[2 * cascade + 1]);
        if (rows.x >= rows.y)
            continue;
        float low = bricks.corners[cascade].y;
        float edge = brick_edge(cascade);
        band = float2(min(band.x, low + edge * float(rows.x)), max(band.y, low + edge * float(rows.y)));
    }
    return band;
}

// Where the line along the sun's direction through `pos` crosses the box of
// `cascade`, and within that the clouds' `band` of heights, as distances towards the
// sun from the plane of the cascade's lattice; x >= y where it does not.
public void shadow_line(uint cascade, float3 pos, float2 band, out float2 box, out float2 stretch)
{
    float3 sun = frame.sun_direction.xyz;
    float3 inverse = safe_inverse(sun);
    float3 low = bricks.corners[cascade].xyz;
    float3 high = low + brick_edge(cascade) * float3(bricks.extent.xyz);
    float3 a = (low - pos) * inverse;
    float3 b = (high - pos) * inverse;
    bool3 between = pos >= low && pos < high;
    float3 near = select(crosses(sun), min(a, b), select(between, float3(-FLOAT_MAX), float3(FLOAT_MAX)));
    float3 far = select(crosses(sun), max(a, b), select(between, float3(FLOAT_MAX), float3(-FLOAT_MAX)));
    float2 across = (band - pos.y) * inverse.y;
    float2 heights = float2(min(across.x, across.y), max(across.x, across.y));
    if (!crosses(sun).y || band.x >= band.y)
        heights = pos.y >= band.x && pos.y < band.y ? float2(-FLOAT_MAX, FLOAT_MAX) : float2(FLOAT_MAX, -FLOAT_MAX);
    float along = dot(pos - low, sun);
    float2 crossing = float2(max(max(near.x, near.y), near.z), min(min(far.x, far.y), far.z));
    box = along + crossing;
    stretch = along + float2(max(crossing.x, heights.x), min(crossing.y, heights.y));
}

// Half-opacity distance for a cloud shadow. At 160 km the solar disk
// projects to about 1.5 km, comparable to a cumulus. Preserve shadows
// over long slant paths at sunset. AirMarch handles diffuse infill.
public static const float AIR_SHADOW_REACH_M = 160000.0;

public float air_shadow_fade(float clear_m)
{
    float u = clear_m / AIR_SHADOW_REACH_M;
    return 1.0 / (1.0 + u * u);
}

// A sun line has the same ice column for every receiver below the layer.
// Keep it separate from the cumulus depths used by the network stencil.
public bool cirrus_enabled()
{
    return (bench.options.z & CLOUD_BENCH_SKY) != 0 && all(bench.cirrus.xyz > 0.0);
}

public uint cirrus_slice(uint cascade)
{
    return SHADOW_SLICES * bricks.size.y + cascade;
}

// The spare channel holds a coarse, horizontal irradiance grid.
// A hemispherical integral varies on a much wider scale than the beam.
public static const uint ICE_SKY_SIDE = 17;

float ice_sky_at(uint cascade, float2 uv)
{
    float side = float(bricks.lists.z / SHADOW_LINE_RAYS);
    float z = (float(cirrus_slice(cascade)) + 0.5) / float((SHADOW_SLICES + 1) * bricks.size.y);
    return sun_shadows.SampleLevel(linear_clamp, float3((saturate(uv) * (ICE_SKY_SIDE - 1) + 0.5) / side, z), 0.0).y;
}

float ice_sky(float3 pos)
{
    if (!cirrus_enabled()) return 1.0;
    float height = length(bench.origin.xyz + pos * bench.origin.w) - PLANET_RADIUS;
    float below = saturate(0.5 + (bench.cirrus.w - height) / ICE_DEPTH_M);
    if (below <= 0.0) return 1.0;
    // Only the two broadest cascades are needed for diffuse light.
    uint last = bricks.size.y - 1;
    uint fine = last > 1 ? last - 2 : 0;
    float2 near_uv = (pos.xz - bricks.corners[fine].xz) / (float2(bricks.extent.xz) * brick_edge(fine));
    float2 far_uv = (pos.xz - bricks.corners[last].xz) / (float2(bricks.extent.xz) * brick_edge(last));
    float2 edge = abs(near_uv - 0.5);
    float2 far_edge = abs(far_uv - 0.5);
    float near_sky = ice_sky_at(fine, near_uv);
    float far_sky = ice_sky_at(last, far_uv);
    float gain = lerp(near_sky, far_sky, smoothstep(0.34, 0.5, max(edge.x, edge.y)));
    return lerp(1.0, gain, below * (1.0 - smoothstep(0.43, 0.5, max(far_edge.x, far_edge.y))));
}

float ice_plane(uint cascade, float3 pos, float radius)
{
    float side = float(bricks.lists.z / SHADOW_LINE_RAYS);
    float2 uv = (sun_ray(cascade, pos) / float(SHADOW_LINE_RAYS) + 0.5) / side;
    float z = (float(cirrus_slice(cascade)) + 0.5) / float((SHADOW_SLICES + 1) * bricks.size.y);
    float t = sun_shadows.SampleLevel(linear_clamp, float3(uv, z), 0.0).x;
    if (radius > 0.0)
    {
        float r = radius / (side * brick_edge(cascade));
        t += sun_shadows.SampleLevel(linear_clamp, float3(uv + float2(r, 0), z), 0.0).x;
        t += sun_shadows.SampleLevel(linear_clamp, float3(uv - float2(r, 0), z), 0.0).x;
        t += sun_shadows.SampleLevel(linear_clamp, float3(uv + float2(0, r), z), 0.0).x;
        t += sun_shadows.SampleLevel(linear_clamp, float3(uv - float2(0, r), z), 0.0).x;
        t *= 0.2;
    }
    // Fade at the edge of the last projection instead of stretching a texel to the horizon.
    if (cascade + 1 < bricks.size.y) return t;
    float edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
    return lerp(t, 1.0, smoothstep(0.47, 0.5, edge));
}

public float cirrus_beam(uint cascade, float3 pos, float footprint = 0.0)
{
    if (!cirrus_enabled()) return 1.0;
    float3 world = bench.origin.xyz + pos * bench.origin.w;
    float radius = length(world);
    float height = radius - PLANET_RADIUS;
    float below = saturate(0.5 + (bench.cirrus.w - height) / ICE_DEPTH_M);
    // A ray from high air can dip through the ice on its way past
    // the planet. The ice plane holds the far (sunward) crossing.
    float along = dot(world, frame.sun_direction.xyz);
    if (below < 1.0 && along < 0.0)
    {
        // Include rays that only graze the upper part of the shell.
        float outer = PLANET_RADIUS + bench.cirrus.w + 0.5 * ICE_DEPTH_M;
        float clearance = (radius - outer) * (radius + outer) - along * along;
        if (clearance < 0.0)
        {
            float t = ice_plane(min(cascade, bricks.size.y - 1), pos, 0.35 * footprint);
            float coverage = smoothstep(0.0, 2.0 * outer * 200.0, -clearance);
            return lerp(lerp(1.0, t, below), t * lerp(t, 1.0, below), coverage);
        }
    }
    if (below <= 0.0) return 1.0;
    float t = ice_plane(min(cascade, bricks.size.y - 1), pos, 0.35 * footprint);
    return lerp(1.0, t, below);
}

// Raw (exact, air-faded) shadow pair from `sun_shadows` at `pos` in `cascade`, before
// applying any clear-air fade past the antisunward end of the cloud band.
public float2 cascade_shadow_raw(uint cascade, float3 pos, float2 band, out float extra_m)
{
    float2 box;
    float2 stretch;
    shadow_line(cascade, pos, band, box, stretch);
    float along = dot(pos - bricks.corners[cascade].xyz, frame.sun_direction.xyz);
    float slice = stretch.x < stretch.y ? saturate((stretch.y - along) / (stretch.y - stretch.x)) * float(SHADOW_SLICES - 1) : 0.0;
    extra_m = stretch.x < stretch.y ? max(stretch.x - along, 0.0) * bench.origin.w : 0.0;
    float side = float(bricks.lists.z / SHADOW_LINE_RAYS);
    float3 size = float3(side, side, float((SHADOW_SLICES + 1) * bricks.size.y));
    float3 at = float3(sun_ray(cascade, pos) / float(SHADOW_LINE_RAYS), float(cascade * SHADOW_SLICES) + slice) + 0.5;
    return sun_shadows.SampleLevel(linear_clamp, at / size, 0.0);
}

// The exact sun beam through the rescaled medium from `pos` on to the sun, between the
// lines of `cascade`'s shadows about it and their two places nearest.
public float cascade_shadow(uint cascade, float3 pos, float2 band)
{
    float unused;
    return cascade_shadow_raw(cascade, pos, band, unused).x;
}

// The distance-faded direct cloud shadow on air/ground at `pos` in `cascade`.
public float cascade_air_shadow(uint cascade, float3 pos, float2 band)
{
    float extra_m;
    float air_t = cascade_shadow_raw(cascade, pos, band, extra_m).y;
    return extra_m > 0.0 ? 1.0 - (1.0 - air_t) * air_shadow_fade(extra_m) : air_t;
}

// Hemispheric diffuse sky visibility at `pos` for atmospheric multiple scattering and
// ground sky irradiance: reads the vertical cloud column above `pos` from `brick_pyramid`
// (independent of sun elevation, so grazing sunset rays never extinguish ambient sky light).
public float overhead_sky_shadow(float3 pos, float2 band)
{
    float above = band.y - pos.y;
    if (!(above > 0.0) || band.x >= band.y)
        return 1.0;
    float box = clamp(above, 1000.0 / bench.origin.w, 4000.0 / bench.origin.w);
    float column = pyramid_reads(pos + float3(0.0, 0.5 * box, 0.0), box).x * box;
    float tau_vert = column * graph_transport();
    return lerp(0.45, 1.0, 1.0 / (1.0 + 0.5 * tau_vert));
}

// Direct solar transmission, overhead sky visibility, and the ice-only
// transmission used to estimate the shadow on twilight skylight.
public float3 sun_shadow(float3 pos)
{
    uint last = bricks.size.y - 1;
    bool inside = cascade_holds(last, pos);
    uint cascade = inside ? cascade_of(pos, 0) : last;
    float ice = cirrus_beam(cascade, pos);
    float sky = ice_sky(pos);
    // No liquid clouds means traceSun never wrote the lower shadow slices.
    if (!inside || pool.counts.x == 0)
        return float3(ice, sky, ice);
    float2 band = float2(sun_shadow_band[0], sun_shadow_band[1]);
    return float3(cascade_air_shadow(cascade, pos, band) * ice, overhead_sky_shadow(pos, band) * sky, ice);
}

// `cascade_air_shadow` averaged over five taps of radius `radius` across the sun's plane.
float filtered_cascade_shadow(uint cascade, float3 pos, float2 band, float radius)
{
    float3 u = bricks.sun_across[0].xyz * radius;
    float3 v = bricks.sun_across[1].xyz * radius;
    float s = cascade_air_shadow(cascade, pos, band);
    s += cascade_air_shadow(cascade, pos + u, band);
    s += cascade_air_shadow(cascade, pos - u, band);
    s += cascade_air_shadow(cascade, pos + v, band);
    s += cascade_air_shadow(cascade, pos - v, band);
    return 0.2 * s;
}

// `sun_shadow` filtered over a footprint `footprint` bench units wide (for soft ground
// penumbrae and wide-angle sky-probe ground hits): picks the cascade matching the footprint
// and blends across adjacent cascades with a 5-tap cross filter in the sun-orthogonal plane.
public float2 sun_shadow_filtered(float3 pos, float footprint)
{
    uint last = bricks.size.y - 1;
    // Ground penumbra grows with distance to the ice, independently of
    // the much lower liquid-cloud deck.
    float ice = 1.0;
    if (cirrus_enabled())
    {
        float3 up = normalize(bench.origin.xyz + pos * bench.origin.w);
        float height = bench.cirrus.w / bench.origin.w;
        float width = max(footprint, 2.0 * SUN_ANGULAR_RADIUS * height / max(dot(up, frame.sun_direction.xyz), 0.05));
        uint c = min(last, uint(max(0.0, floor(log2(width / brick_edge(0))))));
        while (c < last && !cascade_holds(c, pos)) c++;
        ice = cirrus_beam(c, pos, width);
    }
    if (pool.counts.x == 0 || !cascade_holds(last, pos))
        return float2(ice, ice_sky(pos));
    float2 band = float2(sun_shadow_band[0], sun_shadow_band[1]);
    uint fine = cascade_of(pos, 0);
    float diffuse = overhead_sky_shadow(pos, band);
    float level = clamp(log2(max(footprint / brick_edge(0), 1.0)), float(fine), float(last));
    uint c0 = uint(floor(level));
    uint c1 = min(c0 + 1, last);
    float blend = level - float(c0);
    float r0 = 0.35 * max(footprint, brick_edge(c0));
    float s0 = filtered_cascade_shadow(c0, pos, band, r0);
    float filtered = s0;
    if (blend > 0.0 && c1 != c0)
    {
        float r1 = 0.35 * max(footprint, brick_edge(c1));
        filtered = lerp(s0, filtered_cascade_shadow(c1, pos, band, r1), blend);
    }
    return float2(filtered * ice, diffuse * ice_sky(pos));
}

// The pyramid's levels: a cell to a brick, then halved down to one cell.
public uint pyramid_levels()
{
    return firstbithigh(bricks.size.x) + 1;
}

// Level `level` of `cascade`'s pyramid at `pos`, between its cells.
float2 pyramid_level(uint cascade, uint level, float3 pos)
{
    uint3 ext = bricks.extent.xyz;
    uint3 cells = max(ext >> level, 1u);
    float3 scale = float3(ext) / float3(cells);
    float3 cell = (pos - bricks.corners[cascade].xyz) / (brick_edge(cascade) * scale);
    float3 at = clamp(cell, 0.5, float3(cells) - 0.5) + float3(float(2 * ext.x - (2 * ext.x >> level)), 0.0, float(cascade * ext.z));
    return brick_pyramid.SampleLevel(linear_clamp, at / float3(2 * ext.x, ext.y, ext.z * bricks.size.y), 0.0);
}

// The clouds' mean density and mean density times the sun's beam over a box `size` wide
// about `pos`: the finest cascade that holds `pos`, at the level whose cells are that
// wide, between the two levels about it. A box smaller than that cascade's bricks reads
// its bricks' means; past the cascades there is no cloud.
public float2 pyramid_reads(float3 pos, float size)
{
    return pyramid_reads_in(pos, size, cascade_of(pos, 0));
}

public float3 traced_inv_texels()
{
    uint side = bricks.size.w;
    return 1.0 / float3(TRACE_LINES * side, TRACE_LINES * side, TRACE_DEPTH_STRIDE * (bricks.size.z / (side * side)));
}

public float traced_depth_of_fast(uint slot, uint cascade, float3 low, float edge, float3 point, float sun_l1, float3 inv_traced_texels)
{
    float3 at = clamp(point, low, low + edge);
    float3 sun = frame.sun_direction.xyz;
    float through = saturate(sun_plane(at, sun, low, edge) / (edge * sun_l1));
    float2 across = clamp(sun_ray(cascade, at) / float2(trace_spacing2(cascade)) - float2(traced_first(cascade, low)), 0.0, float2(trace_lines2(cascade) - 1));
    uint3 place = slot_place(slot);
    float3 texel = float3(float2(TRACE_LINES * place.xy) + 0.5 + across, float(TRACE_DEPTH_STRIDE * place.z) + 0.5 + through * float(TRACE_DEPTHS - 1));
    return brick_traced.SampleLevel(linear_clamp, texel * inv_traced_texels, 0.0);
}

// Division-free, minimal-VGPR narrow-tap lookup of `(density, density * exp(-share * sun_depth))`.
// Checks `slot == 0` before sampling `brick_voxels` and recomputes cheap bit-shifted `slot_place`
// after the empty-voxel early-out so `tap` and `place` do not stay live across the 3D texture fetch.
public float2 brick_point_density_and_sun_simple(
    float3 tap,
    uint cascade,
    float3 corner,
    float inv_edge,
    uint2 rows,
    float share,
    float inv_sun_l1,
    float3 inv_traced_texels)
{
    uint3 ext = bricks.extent.xyz;
    float3 brick_f = max((tap - corner) * inv_edge, 0.0);
    uint3 brick = min(uint3(brick_f), ext - 1);
    if (brick.y < rows.x || brick.y >= rows.y)
        return 0.0;
    uint g_word = brick_groups[group_index(cascade, brick / GROUP_BRICKS)];
    uint word = brick_table[brick_index(cascade, brick)];
    if ((g_word & GROUP_OCCUPIED) == 0)
        return 0.0;
    bool solid = (word & BRICK_SOLID) != 0;
    uint slot = word >> BRICK_SLOT_SHIFT;
    if (slot == 0)
    {
        if (!solid)
            return 0.0;
        return float2(1.0, cascade_shadow(cascade, tap, float2(sun_shadow_band[0], sun_shadow_band[1])));
    }
    float3 unit = saturate(brick_f - float3(brick));
    float density = 1.0;
    if (!solid)
    {
        float3 texel = float3(BRICK_SAMPLES * slot_place(slot - 1)) + 0.5 + unit * float(BRICK_VOXELS);
        float root = brick_voxels.SampleLevel(linear_clamp, texel * bricks.texel.xyz, 0.0);
        density = root * root;
        if (density <= 0.0)
            return 0.0;
    }
    float3 sun = frame.sun_direction.xyz;
    float through = saturate((dot(max(sun, 0.0), 1.0) - dot(unit, sun)) * inv_sun_l1);
    float3 ax = bricks.sun_across[0].xyz;
    float3 ay = bricks.sun_across[1].xyz;
    uint2 sp = trace_spacing2(cascade);
    float2 inv_sp = 1.0 / float2(sp);
    float2 k_scale = float(BRICK_VOXELS) * inv_sp;
    float2 half_low = k_scale * float2(dot(float3(brick), ax), dot(float3(brick), ay)) + inv_sp * bricks.sun_corners[cascade].xy;
    float2 first = floor(half_low + k_scale * float2(dot(min(ax, 0.0), 1.0), dot(min(ay, 0.0), 1.0)));
    float2 across = clamp(half_low + k_scale * float2(dot(unit, ax), dot(unit, ay)) - first, 0.0, float2(trace_lines2(cascade) - 1));
    uint3 t_place = slot_place(slot - 1);
    float3 t_texel = float3(float2(TRACE_LINES * t_place.xy) + 0.5 + across, float(TRACE_DEPTH_STRIDE * t_place.z) + 0.5 + through * float(TRACE_DEPTHS - 1));
    float depth = brick_traced.SampleLevel(linear_clamp, t_texel * inv_traced_texels, 0.0);
    return float2(density, density * exp(-share * depth));
}

// Fast single-sample mip-0 density read at `pos` in `cascade` (equivalent to `pyramid_reads_in(pos, brick_edge(cascade), cascade).x`).
public float pyramid_base_density(float3 pos, uint cascade, float3 corner, float inv_edge)
{
    uint3 ext = bricks.extent.xyz;
    float3 inv_tex_size = 1.0 / float3(2 * ext.x, ext.y, ext.z * bricks.size.y);
    float3 base_cell = (pos - corner) * inv_edge;
    float3 at = clamp(base_cell, 0.5, float3(ext) - 0.5) + float3(0.0, 0.0, float(cascade * ext.z));
    return brick_pyramid.SampleLevel(linear_clamp, at * inv_tex_size, 0.0).x;
}

// Level `level` of `cascade`'s pyramid at `base_cell = (pos - corner) * inv_edge`.
float2 pyramid_level_pre(uint cascade, uint level, float3 base_cell, uint3 ext, float3 inv_ext, float3 inv_tex_size)
{
    uint3 cells = max(ext >> level, 1u);
    float3 cell = base_cell * (float3(cells) * inv_ext);
    float3 at = clamp(cell, 0.5, float3(cells) - 0.5) + float3(float(2 * ext.x - (2 * ext.x >> level)), 0.0, float(cascade * ext.z));
    return brick_pyramid.SampleLevel(linear_clamp, at * inv_tex_size, 0.0);
}

// Division-free `pyramid_reads_in` using precomputed `base_cell`, `level_f`, `inv_ext`, and `inv_tex_size`.
// Keeps both trilinear samples in the same basic block when `frac > 0` so they dual-issue in one TEX clause.
public float2 pyramid_reads_cell(float3 base_cell, float level_f, uint cascade, float3 inv_ext, float3 inv_tex_size, uint top)
{
    uint3 ext = bricks.extent.xyz;
    uint below = uint(level_f);
    float frac = level_f - float(below);
    if (frac <= 0.0)
        return pyramid_level_pre(cascade, below, base_cell, ext, inv_ext, inv_tex_size);
    float2 a = pyramid_level_pre(cascade, below, base_cell, ext, inv_ext, inv_tex_size);
    float2 b = pyramid_level_pre(cascade, min(below + 1, top), base_cell, ext, inv_ext, inv_tex_size);
    return lerp(a, b, frac);
}

// `pyramid_reads_in` using a precomputed fractional `level_f` and `inv_tex_size`.
public float2 pyramid_reads_pre(float3 pos, float level_f, uint cascade, float3 inv_tex_size, uint top)
{
    uint3 ext = bricks.extent.xyz;
    float3 base_cell = (pos - bricks.corners[cascade].xyz) / brick_edge(cascade);
    return pyramid_reads_cell(base_cell, level_f, cascade, 1.0 / float3(ext), inv_tex_size, top);
}

// `pyramid_reads` where `cascade` is `cascade_of(pos)`.
public float2 pyramid_reads_in(float3 pos, float size, uint cascade)
{
    if (cascade >= bricks.size.y)
        return 0.0;
    uint top = pyramid_levels() - 1;
    uint3 ext = bricks.extent.xyz;
    float3 inv_tex_size = 1.0 / float3(2 * ext.x, ext.y, ext.z * bricks.size.y);
    float level = clamp(log2(size / brick_edge(cascade)), 0.0, float(top));
    return pyramid_reads_pre(pos, level, cascade, inv_tex_size, top);
}

