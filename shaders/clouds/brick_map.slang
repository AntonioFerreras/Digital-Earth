// The clouds' density as the frames make it (src/render/clouds/BrickMap.zig): cubes
// of bricks about the camera, the cascades, each with bricks twice the edge of the one
// before's and as many an axis, so that each lies inside the next, its box made of
// whole groups of the next one's bricks; a point reads the finest cascade that holds
// it and no other. A brick is all air, all cloud, or, where
// a cloud's surface may cross it, a block of voxels in the pool, which
// modes/cloud_bricks.slang's kernels mark and fill.

module brick_map;

import clouds.bench_frame;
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
// The sun's rays (modes/cloud_sun.slang): per cascade a lattice of lines along the
// sun's direction, a voxel of the cascade apart on a plane across it, fixed in the
// bench frame. A slot holds its brick's sun depths, SUN_SAMPLES rays an axis that
// cover the brick as the sun sees it: per ray, the optical depth from the brick's sun
// plane, the plane across the sun's direction through its corner nearest the sun, on
// to the sun. On one plane the depths vary from ray to ray as a shadow does, and a
// point reads between them.
public Texture3D<float> brick_sun;
// Per slot, the first of its brick's rays along each axis of the lattice, x in the
// low half and y in the high.
public StructuredBuffer<uint> brick_sun_first;
// Per cascade, a texel to a ray of its lattice: the optical depth of the whole of it,
// from the sun's end of the cascades to their far end, where a brick reads the ray.
// Less the depth from a point on to the sun it is the depth on past the point.
public Texture2DArray<float> sun_ray_depths;
// The clouds' shadows on the air (modes/cloud_sun.slang's `trace_shadow_lines`): per
// cascade, lines along the sun's direction SHADOW_LINE_RAYS rays of its lattice apart,
// each holding the sun's beam through the rescaled medium on to the sun at
// SHADOW_SLICES places, from the sunward end of its stretch through the cascade's box
// within the clouds' heights to the far end; along z the cascades' slices one after
// another.
public Texture3D<float> sun_shadows;
// The lowest and highest the clouds reach, as `cloud_band` finds them.
public StructuredBuffer<float> sun_shadow_band;
// Per slot, its brick's mean density, as `fill_bricks` last filled it; and the mean of
// the sun's beam through the rescaled medium over the brick, as modes/cloud_sun.slang's
// `sunlit_bricks` made it this frame.
public StructuredBuffer<float> brick_means;
public StructuredBuffer<float> brick_sunlit;
// Per slot, the optical depth at the medium's full extinction from each of its brick's
// SUN_LATTICE_POINTS to the brick's sun plane, as modes/cloud_sun.slang's `sun_lattice`
// walked it this frame: SUN_LATTICE_WORDS of half floats, x fastest.
public StructuredBuffer<uint> brick_sun_lattice;
// Per slot, its brick's mips (modes/cloud_sun.slang's `sun_lattice`): at MIP_NODES points
// along each edge, its corners among them, the cloud's mean density over a cube of
// MIP_CUBE voxels about each and that mean times the sun's beam there through the
// rescaled medium, the slots laid out in the pool as their voxels are.
public Texture3D<float2> brick_mips;
// With CLOUD_BENCH_SUN_TRACE (modes/cloud_sun.slang's `trace_lines`), per slot a block of
// its cascade's lines along the sun, TRACE_SPACING rays of the sun's lattice apart, the
// TRACE_LINES along each axis from the first below the brick's shadow, and per line the
// optical depth to the sun at the medium's full extinction at TRACE_DEPTHS even distances
// along the sun, from the brick's corner nearest the sun to its farthest, the same for
// every line, a line that misses the brick holding its own where it passes the brick's
// neighbours and its nearest crossing line's elsewhere.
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
// A brick spans 8 sqrt(3) voxels across the sun at most, less than 14, so its
// points lie between 15 rays, which are 16 once the first is rounded down.
public static const uint SUN_SAMPLES = 16;
// The points along each edge of a brick, its corners among them, at which `sun_lattice`
// walks to its sun plane, and the words that hold a brick's, two half floats to each.
public static const uint SUN_LATTICE = 5;
public static const uint SUN_LATTICE_POINTS = SUN_LATTICE * SUN_LATTICE * SUN_LATTICE;
public static const uint SUN_LATTICE_WORDS = (SUN_LATTICE_POINTS + 1) / 2;
// The mips' nodes along a brick's edge, which are its lattice's, and the width of the
// cubes about them in voxels: as far apart as the nodes.
public static const uint MIP_NODES = SUN_LATTICE;
public static const uint MIP_CUBE = BRICK_VOXELS / (MIP_NODES - 1);
// The traced lines' spacing in rays of the sun's lattice, a slot's lines along each axis
// and its depths along each line: lines two voxels apart cover a brick's shadow, at most
// BRICK_VOXELS·sqrt(2) across, from the one below it.
public static const uint TRACE_SPACING = 2;
public static const uint TRACE_LINES = 9;
public static const uint TRACE_DEPTHS = 8;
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

public float brick_edge(uint cascade)
{
    return bricks.edge.x * float(1u << cascade);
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
    return uint3(index % ext.x, (index / ext.x) % ext.y, (index / (ext.x * ext.y)) % ext.z);
}

public uint brick_index(uint cascade, uint3 brick)
{
    uint3 ext = bricks.extent.xyz;
    return ((cascade * ext.z + brick.z) * ext.y + brick.y) * ext.x + brick.x;
}

public uint group_index(uint cascade, uint3 group)
{
    uint3 g = bricks.extent.xyz / GROUP_BRICKS;
    return ((cascade * g.z + group.z) * g.y + group.y) * g.x + group.x;
}

// Where a slot lies in the pools, in slots along each axis.
public uint3 slot_place(uint slot)
{
    uint side = bricks.size.w;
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

// A slot's first texel in the sun depths' pool.
public uint3 sun_texel(uint slot)
{
    uint3 place = slot_place(slot);
    return uint3(SUN_SAMPLES * place.xy, place.z);
}

// The first of a slot's rays, of what `brick_sun_first` holds for it.
public uint2 sun_first(uint packed)
{
    return uint2(packed & 0xffff, packed >> 16);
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
    return int2(floor(least / float(TRACE_SPACING)));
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
    float3 from = low + 0.5 * edge - to_bench(frame.camera_position.xyz);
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

// The finest cascade that holds `pos`, or the cascades' count where none does, found
// from `near`, a cascade taken to be near it.
public uint cascade_of(float3 pos, uint near)
{
    uint cascade = min(near, bricks.size.y - 1);
    while (cascade > 0 && cascade_holds(cascade - 1, pos))
        cascade--;
    while (cascade < bricks.size.y && !cascade_holds(cascade, pos))
        cascade++;
    return cascade;
}

// The word of `cascade`'s brick `brick`: none where its row holds no cloud or its group
// no brick, whose table entries are left as they were.
public uint brick_word(uint cascade, uint3 brick)
{
    uint2 rows = uint2(brick_rows[2 * cascade], brick_rows[2 * cascade + 1]);
    bool cloudy = brick.y >= rows.x && brick.y < rows.y;
    return cloudy && brick_groups[group_index(cascade, brick / GROUP_BRICKS)] != 0 ? brick_table[brick_index(cascade, brick)] : 0;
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

    // `near` is a cascade taken to be near where the walk starts.
    public __init(float3 pos, float3 dir, float start, uint near)
    {
        this.pos = pos;
        this.dir = dir;
        inverse = safe_inverse(dir);
        low = 0.0;
        cascade = near;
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
        cascade = cascade_of(at, cascade);
        left = cascade < bricks.size.y ? left - 1 : 0;
        if (left == 0)
            return;
        float edge = brick_edge(cascade);
        float3 corner = bricks.corners[cascade].xyz;
        brick = int3(min(uint3((at - corner) / edge), bricks.extent.xyz - 1));
        uint3 group = uint3(brick) / GROUP_BRICKS;
        uint2 rows = uint2(brick_rows[2 * cascade], brick_rows[2 * cascade + 1]);
        bool cloudy = uint(brick.y) >= rows.x && uint(brick.y) < rows.y;
        // A group lies wholly in this cascade or wholly in the one before, so the walk
        // may step through it brick by brick.
        if (cloudy && brick_groups[group_index(cascade, group)] != 0)
        {
            word = brick_table[brick_index(cascade, uint3(brick))];
            low = corner + float3(brick) * edge;
            step_from(edge, probe);
            return;
        }
        if (cloudy)
        {
            float3 group_low = corner + float3(group) * (edge * float(GROUP_BRICKS));
            stop = box_exit(pos, dir, inverse, group_low, group_low + edge * float(GROUP_BRICKS));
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
        // Either may reach into the cascade before, whose own bricks hold what is there.
        if (cascade > 0)
        {
            float3 inner = bricks.corners[cascade - 1].xyz;
            float entry = box_entry(pos, dir, inverse, inner, inner + 0.5 * edge * float3(bricks.extent.xyz));
            stop = entry > t ? min(stop, entry) : stop;
        }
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
    // it: `plane_depth`, and past the brick's sun plane its sun depths; the walk's
    // alone where the brick has no slot. With CLOUD_BENCH_SUN_TRACE, `traced_depth`.
    public float sun_depth(float3 at, float extinction, float depth_max, float offset)
    {
        uint slot = word >> BRICK_SLOT_SHIFT;
        if ((bench.options.z & CLOUD_BENCH_SUN_TRACE) != 0 && slot != 0)
            return traced_depth(at) * extinction / (bench.medium.x * bench.origin.w);
        float depth = plane_depth(at, extinction, depth_max, offset);
        if (slot == 0 || depth > depth_max)
            return depth;
        return depth + sun_plane_depth(slot - 1, cascade, at);
    }

    // The optical depth from `at`, a point of the stretch's brick, which has a slot, to the
    // sun at the medium's full extinction, from `brick_traced`: between the brick's lines
    // about it, at its share of the brick's extent along the sun. A walk that starts on a
    // brick's face finds the brick a nudge past it, so `at` is taken into it.
    public float traced_depth(float3 point)
    {
        float edge = brick_edge(cascade);
        float3 at = clamp(point, low, low + edge);
        float3 sun = frame.sun_direction.xyz;
        float through = saturate(sun_plane(at, sun, low, edge) / (edge * dot(abs(sun), 1.0)));
        float2 across = clamp(sun_ray(cascade, at) / float(TRACE_SPACING) - float2(traced_first(cascade, low)), 0.0, float(TRACE_LINES - 1));
        uint3 place = slot_place((word >> BRICK_SLOT_SHIFT) - 1);
        uint side = bricks.size.w;
        float3 texels = float3(TRACE_LINES * side, TRACE_LINES * side, TRACE_DEPTHS * (bricks.size.z / (side * side)));
        float3 texel = float3(float2(TRACE_LINES * place.xy) + 0.5 + across, float(TRACE_DEPTHS * place.z) + 0.5 + through * float(TRACE_DEPTHS - 1));
        return brick_traced.SampleLevel(linear_clamp, texel / texels, 0.0);
    }

    // The brick's lowest corner.
    public float3 corner()
    {
        return low;
    }

    // `sun_depth` at the medium's full extinction, the part to the brick's sun plane
    // taken between the brick's `brick_sun_lattice` points about `at` rather than
    // walked; walked where the brick has no slot.
    public float lattice_sun_depth(float3 at, float depth_max)
    {
        uint slot = word >> BRICK_SLOT_SHIFT;
        if (slot == 0)
            return sun_depth(at, bench.medium.x * bench.origin.w, depth_max, 0.5);
        float3 within = clamp((at - low) / brick_edge(cascade) * float(SUN_LATTICE - 1), 0.0, float(SUN_LATTICE - 1));
        uint3 below = min(uint3(within), SUN_LATTICE - 2);
        float3 weight = within - float3(below);
        float depth = 0.0;
        for (uint corner = 0; corner < 8; corner++)
        {
            uint3 side = uint3(corner & 1, (corner >> 1) & 1, corner >> 2);
            uint3 point = below + side;
            uint index = point.x + SUN_LATTICE * (point.y + SUN_LATTICE * point.z);
            float3 share = select(side != 0, weight, 1.0 - weight);
            depth += share.x * share.y * share.z * f16tof32(brick_sun_lattice[(slot - 1) * SUN_LATTICE_WORDS + index / 2] >> (16 * (index & 1)));
        }
        return depth + sun_plane_depth(slot - 1, cascade, at);
    }
};

// The optical depth from the sun plane of the brick of `slot`, in `cascade`, on to the
// sun, between the brick's rays about `at`, a point of the brick.
public float sun_plane_depth(uint slot, uint cascade, float3 at)
{
    // A point on the brick's edge may round to just outside its rays.
    float2 within = clamp(sun_ray(cascade, at) - float2(sun_first(brick_sun_first[slot])), 0.0, float(SUN_SAMPLES - 1));
    uint side = bricks.size.w;
    float3 texels = float3(SUN_SAMPLES * side, SUN_SAMPLES * side, bricks.size.z / (side * side));
    return brick_sun.SampleLevel(linear_clamp, (float3(sun_texel(slot)) + float3(0.5 + within, 0.5)) / texels, 0.0);
}

// The optical depth of the whole of the sun's ray through `at`, between the rays of
// `cascade`'s lattice about it, which a brick that holds `at` reads.
public float sun_ray_depth(uint cascade, float3 at)
{
    if ((bench.options.z & CLOUD_BENCH_SUN_TRACE) != 0)
    {
        float lines = float(bricks.lists.z / TRACE_SPACING);
        float2 line = sun_ray(cascade, at) / float(TRACE_SPACING) + 0.5;
        return traced_lines.SampleLevel(linear_clamp, float3(line / lines, float(cascade)), 0.0);
    }
    float2 ray = sun_ray(cascade, at);
    float2 below = floor(ray);
    float2 weight = ray - below;
    int4 texel = int4(int2(below), int(cascade), 0);
    float2 near = float2(sun_ray_depths.Load(texel), sun_ray_depths.Load(texel + int4(1, 0, 0, 0)));
    float2 far = float2(sun_ray_depths.Load(texel + int4(0, 1, 0, 0)), sun_ray_depths.Load(texel + int4(1, 1, 0, 0)));
    return lerp(lerp(near.x, near.y, weight.x), lerp(far.x, far.y, weight.x), weight.y);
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

// The sun's beam through the rescaled medium from `pos` on to the sun, between the
// lines of `cascade`'s shadows about it and their two places nearest.
public float cascade_shadow(uint cascade, float3 pos, float2 band)
{
    float2 box;
    float2 stretch;
    shadow_line(cascade, pos, band, box, stretch);
    float along = dot(pos - bricks.corners[cascade].xyz, frame.sun_direction.xyz);
    float slice = stretch.x < stretch.y ? saturate((stretch.y - along) / (stretch.y - stretch.x)) * float(SHADOW_SLICES - 1) : 0.0;
    float side = float(bricks.lists.z / SHADOW_LINE_RAYS);
    float3 size = float3(side, side, float(SHADOW_SLICES * bricks.size.y));
    float3 at = float3(sun_ray(cascade, pos) / float(SHADOW_LINE_RAYS), float(cascade * SHADOW_SLICES) + slice) + 0.5;
    return sun_shadows.SampleLevel(linear_clamp, at / size, 0.0);
}

// `cascade_shadow` of the finest cascade that holds `pos`, and of the last: the beam,
// and the same blurred over the last cascade's lines; all of the beam past them.
public float2 sun_shadow(float3 pos)
{
    uint last = bricks.size.y - 1;
    if (!cascade_holds(last, pos))
        return float2(1.0);
    float2 band = float2(sun_shadow_band[0], sun_shadow_band[1]);
    uint cascade = cascade_of(pos, 0);
    float coarse = cascade_shadow(last, pos, band);
    return float2(cascade == last ? coarse : cascade_shadow(cascade, pos, band), coarse);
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

// The mean density and mean density times the sun's beam over a box `size` wide about
// `pos`, a point of `cascade`, the box narrower than a brick: its brick's mips between
// their nodes, and for a box wider than their cubes blended towards the pyramid's first
// level, a brick wide, by the log of its width. A brick without a slot, of air or all
// cloud, reads that level alone. A box narrower than the cubes reads them.
public float2 mip_reads_in(float3 pos, float size, uint cascade)
{
    BrickWalk walk = BrickWalk(pos, cascade);
    uint slot = walk.word >> BRICK_SLOT_SHIFT;
    if (slot == 0)
        return pyramid_level(cascade, 0, pos);
    float edge = brick_edge(cascade);
    float3 within = saturate((pos - walk.low) / edge) * float(MIP_NODES - 1);
    float3 texel = float3(MIP_NODES * slot_place(slot - 1)) + 0.5 + within;
    float2 mip = brick_mips.SampleLevel(linear_clamp, texel * bricks.texel.xyz * float(BRICK_SAMPLES) / float(MIP_NODES), 0.0);
    float wide = saturate(log2(size * float(BRICK_VOXELS) / (float(MIP_CUBE) * edge)) / log2(float(MIP_NODES - 1)));
    return wide > 0.0 ? lerp(mip, pyramid_level(cascade, 0, pos), wide) : mip;
}

// `pyramid_reads` where `cascade` is `cascade_of(pos)`.
public float2 pyramid_reads_in(float3 pos, float size, uint cascade)
{
    if (cascade >= bricks.size.y)
        return 0.0;
    uint top = pyramid_levels() - 1;
    float level = clamp(log2(size / brick_edge(cascade)), 0.0, float(top));
    uint below = uint(level);
    return lerp(pyramid_level(cascade, below, pos), pyramid_level(cascade, min(below + 1, top), pos), level - float(below));
}

