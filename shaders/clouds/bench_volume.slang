// The cloud bench's volumes (src/render/CloudBench.zig): each a density grid in its
// own frame, cloud units, stored as its encoded square root
// (src/render/DensityAtlas.zig), with a majorant per cell of `grid_size.w` voxels per
// edge that bounds the filtered density anywhere in the cell. Every volume's density
// and majorants share one texture each, so that a read binds nothing per volume. The
// volumes' boxes may overlap, where their extinctions add; the `*_volumes` functions
// track through them all, a volume at a time, the first `count` volumes: a kernel
// that passes a count known at compile time has their loops unrolled and every
// volume's uniforms at constant offsets, which instructions read directly.
//
// Importing this module declares the bench's globals next to those of
// shared/bindings.slang.

module bench_volume;

import atmosphere.phase;
import common.constants;
import common.rng;
import common.sampling;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

public ConstantBuffer<CloudBenchUniforms> bench;
// Every volume's density's root over its largest, side by side.
public Texture3D<float> bench_density;
// Per volume, the majorants of its cells, then of cells 2 and 4 times as large per
// axis, for walks of level 1 and 2, stacked along z.
public Texture3D<float> bench_majorants;
// Per volume, its density's levels: its mean density over cells of 2^level voxels per
// axis, air past its grid, for levels DENSITY_LOD_FIRST to DENSITY_LOD_LAST, one after
// another along z from its `lods.x`.
public Texture3D<float> bench_density_lods;
public static const uint DENSITY_LOD_FIRST = 3;
public static const uint DENSITY_LOD_LAST = 7;

// `xz` turned by the angle of cosine and sine `turn`, counter-clockwise seen from
// above.
public float2 turned(float2 xz, float2 turn)
{
    return float2(turn.x * xz.x + turn.y * xz.y, turn.x * xz.y - turn.y * xz.x);
}

// The bench frame's position of `world`, planet-centred metres.
public float3 to_bench(float3 world)
{
    float3 u = (world - bench.origin.xyz) / bench.origin.w;
    float2 xz = turned(u.xz, bench.turn.xy) + bench.turn.zw;
    return float3(xz.x, u.y, xz.y);
}

// The bench frame's direction of `world`'s, planet-centred.
public float3 bench_direction(float3 world)
{
    float2 xz = turned(world.xz, bench.turn.xy);
    return float3(xz.x, world.y, xz.y);
}

// The planet-centred direction of the bench frame's `dir`.
public float3 world_direction(float3 dir)
{
    float2 xz = turned(dir.xz, float2(bench.turn.x, -bench.turn.y));
    return float3(xz.x, dir.y, xz.y);
}

// The direction towards the sun, in the bench frame.
public float3 bench_sun_direction()
{
    return bench_direction(frame.sun_direction.xyz);
}

// Two directions square to the sun's and to each other.
public void sun_frame(float3 sun, out float3 across, out float3 across2)
{
    across = normalize(cross(sun, abs(sun.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
    across2 = cross(sun, across);
}

// The finest voxel edge over the volumes.
public float finest_voxel(uint count)
{
    float voxel = FLOAT_MAX;
    for (uint volume = 0; volume < count; volume++)
        voxel = min(voxel, bench.volumes[volume].grid_min.w);
    return voxel;
}

// Direction components below it count as zero: a ray that crosses the grid moves
// far less than a voxel along them, and their crossing distances along the walk would
// exceed what floats resolve, so that the walk never finishes.
static const float PARALLEL_COMPONENT = 1e-8;

bool3 crosses(float3 dir)
{
    return abs(dir) >= PARALLEL_COMPONENT;
}

// 1 / dir, finite: shader float division by zero need not give infinity, and axis
// rays (the light grid's up and down, a sun on the horizon) have zero components.
public float3 safe_inverse(float3 dir)
{
    return 1.0 / select(crosses(dir), dir, float3(1e-30));
}

// A volume's grid, in its own frame moved to its pivot, where its methods take
// positions and directions: `local` takes the bench frame's there, once per ray, so
// that the steps along it cost what they would in the bench frame.
public struct BenchVolume
{
    public uint index;
    // Where the pivot lies in the bench frame, and the cosine and sine of the
    // volume's turn there.
    float3 pivot_at;
    float2 turn;
    public float3 grid_min;
    public float3 grid_extent;
    public float voxel;
    public uint3 cells;
    // Of a majorant cell.
    public float cell_length;
    public float extinction;
    // Voxels per axis.
    public uint3 size;
    // xyz: its first texel in `bench_density`; w: the density an encoded 1 stands for.
    float4 density_origin;
    // Past which its density is clipped.
    float density_max;
    // Its first slice in `bench_majorants` of each walk level.
    uint3 majorant_firsts;
    // Its first slice in `bench_density_lods`.
    uint lods_first;

    // Reads the fields one by one, as a copy of the whole indexed struct goes through
    // local memory.
    public __init(uint index)
    {
        this.index = index;
        float4 turn_pivot = bench.volumes[index].turn;
        float3 pivot = float3(turn_pivot.z, 0.0, turn_pivot.w);
        float4 shift = bench.volumes[index].shift;
        pivot_at = shift.xyz + pivot;
        density_max = shift.w;
        turn = turn_pivot.xy;
        uint4 grid_size = bench.volumes[index].grid_size;
        size = grid_size.xyz;
        voxel = bench.volumes[index].grid_min.w;
        grid_min = bench.volumes[index].grid_min.xyz - pivot;
        grid_extent = float3(size) * voxel;
        cells = (size + grid_size.w - 1) / grid_size.w;
        cell_length = float(grid_size.w) * voxel;
        extinction = bench.medium.x * bench.origin.w;
        density_origin = bench.volumes[index].density;
        majorant_firsts = bench.volumes[index].firsts.xyz;
        lods_first = bench.volumes[index].lods.x;
    }

    public float3 local(float3 pos)
    {
        float3 r = pos - pivot_at;
        float2 xz = turned(r.xz, float2(turn.x, -turn.y));
        return float3(xz.x, r.y, xz.y);
    }

    public float3 local_direction(float3 dir)
    {
        float2 xz = turned(dir.xz, float2(turn.x, -turn.y));
        return float3(xz.x, dir.y, xz.y);
    }

    public float3 bench_position(float3 q)
    {
        float2 xz = turned(q.xz, turn);
        return float3(xz.x, q.y, xz.y) + pivot_at;
    }

    // The density at voxel coordinates `q`, the square of the roots filtered as a
    // clamping trilinear sampler filters the dense grid.
    public float density(float3 q)
    {
        // The clamp to the outer voxels' centres gives what the sampler's clamp to the
        // edge gives, and keeps the filter off the neighbouring volumes' texels.
        float3 t = clamp(q, 0.5, float3(size) - 0.5);
        float root = bench_density.SampleLevel(linear_clamp, (t + density_origin.xyz) * bench.atlas_texel.xyz, 0.0);
        return min(density_origin.w * root * root, density_max);
    }

    // The majorant of cell `cell` of walk level `level`.
    public float majorant(uint3 cell, uint level)
    {
        // Selected, not indexed: a vector indexed at run time goes through local memory.
        uint first = level == 0 ? majorant_firsts.x : level == 1 ? majorant_firsts.y : majorant_firsts.z;
        return min(bench_majorants.Load(int4(cell.xy, first + cell.z, 0)), density_max);
    }

    // Its first slice in `bench_density_lods` of the cells of 2^level voxels.
    public uint lods_slice(uint level)
    {
        uint first = lods_first;
        for (uint below = DENSITY_LOD_FIRST; below < level; below++)
            first += (size.z + (1u << below) - 1) >> below;
        return first;
    }

    // Where `q` reads the cells of 2^level voxels, DENSITY_LOD_FIRST to
    // DENSITY_LOD_LAST, in `bench_density_lods`'s layout, trilinear between their
    // centres: the texture coordinate.
    public float3 lods_coordinate(float3 q, uint level)
    {
        uint3 cells = (size + (1u << level) - 1) >> level;
        // Clamped to the outer cells' centres, which keeps the filter off the
        // neighbouring levels' and volumes' cells.
        float3 t = clamp((q - grid_min) / (voxel * float(1u << level)), 0.5, float3(cells) - 0.5);
        uint3 texels;
        bench_density_lods.GetDimensions(texels.x, texels.y, texels.z);
        return float3(t.xy, t.z + float(lods_slice(level))) / float3(texels);
    }

    // The mean extinction over the cells of a level at `coordinate` of `lods_coordinate`.
    public float mean_extinction(float3 coordinate)
    {
        return extinction * min(bench_density_lods.SampleLevel(linear_clamp, coordinate, 0.0), density_max);
    }

    public bool contains(float3 q)
    {
        return all(q >= grid_min && q < grid_min + grid_extent);
    }

    public float extinction_at(float3 q)
    {
        return extinction * density((q - grid_min) / voxel);
    }

    // The tricubic B-spline's eight trilinear reads. Its support reaches two voxels,
    // so it may exceed the majorant slightly, which only paces a march.
    public float extinction_cubic(float3 q)
    {
        // Taps in voxel coordinates, as the grid's size is left at one.
        CubicTaps<3> taps = CubicTaps<3>((q - grid_min) / voxel - 0.5, float3(1.0));
        float filtered = 0.0;
        for (uint lobe = 0; lobe < 8; lobe++)
        {
            bool3 up = bool3((lobe & 1) != 0, (lobe & 2) != 0, (lobe & 4) != 0);
            float3 weight = select(up, taps.g1, taps.g0);
            filtered += weight.x * weight.y * weight.z * density(select(up, taps.upper, taps.lower));
        }
        return extinction * filtered;
    }

    // Where the ray enters and leaves the grid's box; entry >= exit for a miss.
    public float2 box_range(float3 q, float3 dir)
    {
        float3 inverse = safe_inverse(dir);
        float3 t0 = (grid_min - q) * inverse;
        float3 t1 = (grid_min + grid_extent - q) * inverse;
        float3 near = min(t0, t1);
        float3 far = max(t0, t1);
        return float2(max(max(near.x, near.y), near.z), min(min(far.x, far.y), far.z));
    }
};

// The sky's table (modes/cloud_bench_sky.slang): radiance by direction about +Y, the
// vertical at the cloud, in Hillaire's latitude mapping, which spends texels near the
// horizon.
public static const uint2 BENCH_SKY_SIZE = uint2(256, 128);
// The scatters modes/cloud_bench_sky.slang's `bake_sky_scatters` blurs the sky by, none
// first. Past them the droplets' phase has faded the bands above the sky's harmonics
// to a hundredth.
public static const uint BENCH_SKY_SCATTERS = 6;
// Where the sky's harmonics in the sun's frame start along modes/cloud_bench_sky.slang's
// `bench_sun_target`, past the sun's irradiance and the sky's own harmonics, and then the
// flux of the sky's light per harmonic of the transmittance, each axis's in turn.
public static const uint BENCH_SUN_FRAME_SKY = 1 + SH3_COUNT;
public static const uint BENCH_SKY_DIRECT_FLUX = BENCH_SUN_FRAME_SKY + SH2_COUNT;

public float2 sky_uv(float3 dir)
{
    float elevation = asin(clamp(dir.y, -1.0, 1.0));
    float v = 0.5 + 0.5 * sign(elevation) * sqrt(abs(elevation) / (0.5 * PI));
    return float2(atan2(dir.z, dir.x) / (2.0 * PI) + 0.5, v);
}

public float3 sky_direction(float2 uv)
{
    float signed_v = 2.0 * uv.y - 1.0;
    float elevation = sign(signed_v) * signed_v * signed_v * 0.5 * PI;
    float azimuth = (uv.x - 0.5) * 2.0 * PI;
    return float3(cos(elevation) * cos(azimuth), sin(elevation), cos(elevation) * sin(azimuth));
}

// A ray's walk through the majorant cells (Amanatides and Woo 1987), or at `level`
// through cells 2^level times as large, over [start, end): the current cell spans
// [start, stop) with extinction majorant `majorant`.
public struct MajorantWalk
{
    public float start;
    public float stop;
    public float end;
    public float majorant;
    int3 cell;
    int3 step;
    float3 t_next;
    float3 t_delta;
    int3 cells;
    uint level;

    public __init(BenchVolume volume, float3 pos, float3 dir, float start, float end, uint level)
    {
        this.end = end;
        this.level = level;
        cells = int3((volume.cells + (1u << level) - 1) >> level);
        float cell_length = volume.cell_length * float(1u << level);
        float3 inverse = safe_inverse(dir);
        // Clamped, as rounding may put the entry point just outside the box.
        float3 entry = (pos + start * dir - volume.grid_min) / cell_length;
        cell = clamp(int3(floor(entry)), int3(0), cells - 1);
        step = select(crosses(dir), int3(sign(dir)), int3(0));
        float3 boundary = volume.grid_min + (float3(cell) + float3(step > 0)) * cell_length;
        // An axis the ray runs along never steps.
        t_next = select(crosses(dir), (boundary - pos) * inverse, float3(FLOAT_MAX));
        t_delta = select(crosses(dir), abs(cell_length * inverse), float3(FLOAT_MAX));
        enter(start, volume);
    }

    public bool active()
    {
        return start < end;
    }

    // Steps of at least `step` and at most `step_max` through the current cell, `count`
    // of `length` each, longer where its majorant optical depth per step stays below
    // STEP_MAJORANT_DEPTH times 1 + `depth`, the optical depth already marched, and
    // `scale` times as many. Thin cloud takes few, and so does a march deep into
    // cloud, whose light falls as exp(-depth) so that an error in it counts the less.
    public void steps(float step, float step_max, float depth, float scale, out uint count, out float length)
    {
        march_steps(stop - start, majorant, step, step_max, depth, scale, count, length);
    }

    // Moves to the next cell along the ray.
    [mutating]
    public void advance(BenchVolume volume)
    {
        uint axis = t_next.x < t_next.y ? (t_next.x < t_next.z ? 0 : 2) : (t_next.y < t_next.z ? 1 : 2);
        // Masked, not indexed by `axis`, which would put the walk in local memory.
        bool3 moved = axis == uint3(0, 1, 2);
        cell += select(moved, step, int3(0));
        t_next += select(moved, t_delta, float3(0.0));
        // A cell before the first wraps to past the last.
        if (any(uint3(select(moved, cell, int3(0))) >= uint3(cells)))
        {
            start = end;
            return;
        }
        enter(stop, volume);
    }

    [mutating]
    void enter(float t, BenchVolume volume)
    {
        start = t;
        stop = min(min(min(t_next.x, t_next.y), t_next.z), end);
        majorant = volume.extinction * volume.majorant(uint3(cell), level);
    }
};

static const float STEP_MAJORANT_DEPTH = 0.25;

// `MajorantWalk.steps` over `span` under `majorant`.
public void march_steps(float span, float majorant, float step, float step_max, float depth, float scale, out uint count, out float length)
{
    count = uint(ceil(scale * span / clamp(STEP_MAJORANT_DEPTH * (1.0 + depth) / majorant, step, step_max)));
    length = span / float(count);
}

// The ray's interval from `start` to the next boundary of the volumes' boxes:
// `inside` of them hold it, `first` the first. Where none does it ends where the next
// box begins, or at FLOAT_MAX past the last.
public struct BoxInterval
{
    public float start;
    public float end;
    public uint inside;
    public uint first;

    public __init(float3 pos, float3 dir, float start, uint count)
    {
        this.start = start;
        end = FLOAT_MAX;
        inside = 0;
        first = 0;
        for (uint index = 0; index < count; index++)
        {
            BenchVolume volume = BenchVolume(index);
            float2 range = volume.box_range(volume.local(pos), volume.local_direction(dir));
            if (!(range.x < range.y) || range.y <= start)
                continue;
            if (range.x <= start)
            {
                first = inside == 0 ? index : first;
                inside++;
                end = min(end, range.y);
            }
            else
                end = min(end, range.x);
        }
    }
};

// The ray's part inside the grid's box before `t_max`; empty when start >= end.
public float2 grid_span(BenchVolume volume, float3 pos, float3 dir, float t_max)
{
    float2 range = volume.box_range(pos, dir);
    return float2(max(range.x, 0.0), min(range.y, t_max));
}

// The distance to the ray's first real collision before `t_max` by delta tracking,
// or a negative value for none.
public float sample_collision(BenchVolume volume, float3 bench_pos, float3 bench_dir, float t_max, inout Rng rng)
{
    float3 pos = volume.local(bench_pos);
    float3 dir = volume.local_direction(bench_dir);
    float2 span = grid_span(volume, pos, dir, t_max);
    if (!(span.x < span.y))
        return -1.0;
    for (MajorantWalk walk = MajorantWalk(volume, pos, dir, span.x, span.y, 0); walk.active(); walk.advance(volume))
    {
        if (!(walk.majorant > 0.0))
            continue;
        float t = walk.start;
        while (true)
        {
            float4 u = rng.next4();
            t -= log(1.0 - u.x) / walk.majorant;
            if (t >= walk.stop)
                break;
            if (u.y * walk.majorant < volume.extinction_at(pos + t * dir))
                return t;
        }
    }
    return -1.0;
}

// Below it ratio tracking plays Russian roulette, so that deep rays stop early.
static const float ROULETTE_TRANSMITTANCE = 0.1;

// An unbiased estimate of the transmittance through the grid along the whole ray,
// by ratio tracking.
public float transmittance(BenchVolume volume, float3 bench_pos, float3 bench_dir, inout Rng rng)
{
    float3 pos = volume.local(bench_pos);
    float3 dir = volume.local_direction(bench_dir);
    float2 span = grid_span(volume, pos, dir, FLOAT_MAX);
    if (!(span.x < span.y))
        return 1.0;
    float result = 1.0;
    for (MajorantWalk walk = MajorantWalk(volume, pos, dir, span.x, span.y, 0); walk.active(); walk.advance(volume))
    {
        if (!(walk.majorant > 0.0))
            continue;
        float t = walk.start;
        while (true)
        {
            float4 u = rng.next4();
            t -= log(1.0 - u.x) / walk.majorant;
            if (t >= walk.stop)
                break;
            result *= 1.0 - volume.extinction_at(pos + t * dir) / walk.majorant;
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

// The optical depth through the grid along the ray to `t_max`, by steps of at most
// `step` in the cells of walk level `level` that hold cloud, each read `offset` of its
// length along, or a value past `depth_max` once it exceeds it. Read at STEP_MIDPOINT
// the march is a fixed quadrature; read at a draw its error is noise the samples
// average away, which the steps' growth with depth would otherwise leave as structure.
public static const float STEP_MIDPOINT = 0.5;

public float optical_depth(BenchVolume volume, float3 bench_pos, float3 bench_dir, float t_max, float step, float depth_max, uint level, float offset)
{
    float3 pos = volume.local(bench_pos);
    float3 dir = volume.local_direction(bench_dir);
    float2 span = grid_span(volume, pos, dir, t_max);
    if (!(span.x < span.y))
        return 0.0;
    float depth = 0.0;
    for (MajorantWalk walk = MajorantWalk(volume, pos, dir, span.x, span.y, level); walk.active() && depth <= depth_max;
         walk.advance(volume))
    {
        if (!(walk.majorant > 0.0))
            continue;
        uint count;
        float dt;
        walk.steps(step, FLOAT_MAX, depth, 1.0, count, dt);
        for (uint i = 0; i < count; i++)
            depth += volume.extinction_at(pos + (walk.start + (float(i) + offset) * dt) * dir) * dt;
    }
    return depth;
}


// The nearest collision over the volumes, each sampled by `sample_collision` before
// the nearest so far, which draws it in their summed extinction: x the distance,
// negative for none; y the volume.
public float2 sample_collision_volumes(float3 pos, float3 dir, float t_max, uint count, inout Rng rng)
{
    float2 nearest = float2(-1.0, 0.0);
    for (uint volume = 0; volume < count; volume++)
    {
        float t = sample_collision(BenchVolume(volume), pos, dir, nearest.x < 0.0 ? t_max : nearest.x, rng);
        if (t >= 0.0)
            nearest = float2(t, float(volume));
    }
    return nearest;
}

// The transmittance through the volumes along the whole ray, by `transmittance`.
public float transmittance_volumes(float3 pos, float3 dir, uint count, inout Rng rng)
{
    float result = 1.0;
    for (uint volume = 0; volume < count && result > 0.0; volume++)
        result *= transmittance(BenchVolume(volume), pos, dir, rng);
    return result;
}

// The optical depth through the volumes along the ray to `t_max`, by `optical_depth`
// in each with steps of `step_voxels` of its voxels read `offset` along, or a value
// past `depth_max` once it exceeds it.
public float optical_depth_volumes(float3 pos, float3 dir, float t_max, float step_voxels, float depth_max, uint level, uint count, float offset)
{
    float depth = 0.0;
    // Bounded by the count alone, which keeps the index the same across the warp; a
    // walk with no depth left ends at once.
    for (uint index = 0; index < count; index++)
    {
        BenchVolume volume = BenchVolume(index);
        depth += optical_depth(volume, pos, dir, t_max, step_voxels * volume.voxel, depth_max - depth, level, offset);
    }
    return depth;
}
