// The view network (src/render/clouds/ViewNetwork.zig, python/clouds/light_network): the
// light a point of the clouds scatters towards the camera past the sun's single scatter,
// from a stencil of the cloud about it turned with the sun and the view (Hu et al.
// 2023's MRPNN reads the cloud so). Its lengths are in transport mean free paths.

import atmosphere.phase;
import atmosphere.scattering_luts;
import clouds.air;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.light_network;
import clouds.sky_probes;
import common.constants;
import shared.bindings;
import shared.uniforms;

// The stencil's levels, each's taps twice as far out as the last's from STENCIL_NEAREST
// transport mean free paths, and each tap's box as wide as the tap lies far: at every
// level the axes and the cube's diagonals of a frame turned with the sun as its y and
// the view's part across the sun as its x, so that one stencil serves every sun and view.
// From STENCIL_ANCHOR_LEVEL on the vertical's part across the sun is the x in the view's
// place: about the sun the view's frame turns once, and the far taps turned with it would
// draw their reads' differences as a wheel about the sun's place in the image.
public static const uint STENCIL_LEVELS = 10;
public static const float STENCIL_NEAREST = 0.5;
public static const uint STENCIL_DIRECTIONS = 14;
// The level from which every tap reads the pyramid, however coarse its cascade.
public static const uint STENCIL_WIDE_LEVEL = 7;
public static const uint STENCIL_ANCHOR_LEVEL = 6;
// Per level and direction, the density and the sun's beam through the rescaled medium.
public static const uint STENCIL_VALUES = 2 * STENCIL_LEVELS * STENCIL_DIRECTIONS;

// The stencil's frame for a sun towards `sun` and a view along `view`: x, y and z.
public float3x3 stencil_frame(float3 sun, float3 view)
{
    float3 across = view - dot(view, sun) * sun;
    // A view along the sun's line leaves the turn about it free.
    if (dot(across, across) < 1e-8)
        across = abs(sun.x) < 0.9 ? float3(1.0, 0.0, 0.0) - sun.x * sun : float3(0.0, 0.0, 1.0) - sun.z * sun;
    float3 x = normalize(across);
    return float3x3(x, sun, cross(x, sun));
}

// The stencil's `index`-th direction in its frame: the axes, then the cube's diagonals.
public float3 stencil_direction(uint index)
{
    if (index < 6)
    {
        float3 axis = 0.0;
        axis[index / 2] = index % 2 == 0 ? 1.0 : -1.0;
        return axis;
    }
    uint corner = index - 6;
    return normalize(select((uint3(corner, corner >> 1, corner >> 2) & 1u) != 0, float3(-1.0), float3(1.0)));
}

// The distance out of the stencil's level `level`, bench units.
public float stencil_reach(uint level)
{
    return STENCIL_NEAREST * float(1u << level) / graph_transport();
}

// The stencil about `pos` for a view along `view`: per level and direction, the density
// and the density times the sun's beam through the rescaled medium. A box as wide as a
// brick of the tap's cascade or wider reads the pyramid; a narrower one reads the tap
// itself with traced sun depths, or none of the cloud where the tap is air.
public void stencil_reads(float3 pos, float3 view, uint first, out float reads[STENCIL_VALUES])
{
    float3 sun = frame.sun_direction.xyz;
    float3x3 turned = stencil_frame(sun, view);
    float3x3 anchored = stencil_frame(sun, float3(0.0, 1.0, 0.0));
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float full = bench.medium.x * bench.origin.w;
    bool narrow = (bench.options.z & CLOUD_BENCH_NARROW_PYRAMID) == 0;
    // Each tap's cascade is searched for from the last tap's.
    uint near = 0;
    for (uint level = first; level < STENCIL_LEVELS; level++)
    {
        float far = stencil_reach(level);
        float3x3 axes = level < STENCIL_ANCHOR_LEVEL ? turned : anchored;
        for (uint d = 0; d < STENCIL_DIRECTIONS; d++)
        {
            float3 tap = pos + far * mul(stencil_direction(d), axes);
            uint value = 2 * ((level - first) * STENCIL_DIRECTIONS + d);
            uint cascade = cascade_of(tap, near);
            near = min(cascade, bricks.size.y - 1);
            float2 read = 0.0;
            // Wide stencil levels (64-256 transport mean free paths) were fitted to
            // pyramid averages whose std is ~0.001-0.002 (normalization scale up to 1000x).
            // In coarse cascades (4-6) where `brick_edge(cascade)` exceeds `far`, falling
            // back to an unblurred single-point sample feeds raw voxel density (~0.2) into
            // a 1000x-scaled input (z ~ +95), blowing up the sun head into bright spots.
            if (cascade < bricks.size.y && (far >= brick_edge(cascade) || level >= STENCIL_WIDE_LEVEL || !narrow))
                read = pyramid_reads_in(tap, far, cascade);
            else if (cascade < bricks.size.y)
            {
                BrickWalk walk = BrickWalk(tap, cascade);
                if (!walk.air())
                {
                    float depth = walk.sun_depth(tap, full, BEAM_DEPTH_MAX, 0.5);
                    float density = walk.density(tap);
                    read = float2(density, density * exp(-share * depth));
                }
            }
            reads[value] = read.x;
            reads[value + 1] = read.y;
        }
    }
}

// The network as src/render/clouds/LightNetwork.zig's `packViewWeights` lays it out
// from python/clouds/light_network/train_view.py's: the inputs' means and scales as
// floats, then each layer's weights as half floats by rows and its biases, the first
// layer's split into chunks of VIEW_CHUNK inputs: the point's own and the view's, then
// each level of the stencil.
public ByteAddressBuffer view_weights;
// The stencil's nearest level the network reads (docs/research/20261127-light-network.md,
// "The view network's cost per pixel", "The stencil from level 2" and "The stencil from level 3").
// python/clouds/light_network/train_view.py's VIEW_FIRST_LEVEL.
public static const uint VIEW_FIRST_LEVEL = 3;
// One past the farthest level it reads: the stencil's last adds nothing to the fit ("What the sun's error is not").
// python/clouds/light_network/train_view.py's VIEW_LAST_LEVEL.
static const uint VIEW_LAST_LEVEL = 9;
static const uint VIEW_LEVELS = VIEW_LAST_LEVEL - VIEW_FIRST_LEVEL;
// Per level, the network's inputs: each tap's density and density times the beam, then the
// beams' mean weighed by the density, the sun's shadow blurred over the level.
static const uint VIEW_LEVEL_INPUTS = 2 * STENCIL_DIRECTIONS + 1;
static const uint VIEW_STENCIL_VALUES = VIEW_LEVELS * VIEW_LEVEL_INPUTS;
// What the network reads of the cloud behind the point along the view, of optical depth
// d: exp(-d) and d exp(-d), the chances that light from behind arrives after no scatter and
// after one. Droplets scatter forwards, so a thin edge passes on what lies behind it, and
// the stencil's boxes do not tell an edge before the sky from one before more cloud.
static const uint VIEW_ONWARD_ARRIVALS = 2;
// A point's own reads as the light network's (`own_reads`), the cosine between the view
// and the sun and the view's height, the stencil from VIEW_FIRST_LEVEL, per direction of
// the stencil the phase of the sun's light turned at its tap towards the point and there
// towards the view, in the rescaled medium, and the vertical along the stencil's x and z.
// The stencil turns with the sun, and with a low sun only those tell which of its taps lie
// above the point, under the bright sky, and which below. Last, VIEW_ONWARD_ARRIVALS.
public static const uint VIEW_INPUTS = NETWORK_OWN + 2 + VIEW_STENCIL_VALUES + STENCIL_DIRECTIONS + 2 + VIEW_ONWARD_ARRIVALS;
// The least summed density over a level of the stencil whose beams' mean the network takes.
static const float BLURRED_DENSITY_MIN = 1e-6;
public static const uint VIEW_WIDTH = 64;
public static const uint VIEW_LAYERS = 3;
// A trunk of VIEW_LAYERS from every input but the sun's shadow (the first VIEW_SUN_DEPTHS,
// the point's own optical depths to the sun and past it, and the stencil's beams), whose
// last layer gives per node of the sky (clouds/bench_frame.slang's SKY_NODES) the log of
// the light a unit radiance there gives; and the sun's head, one more layer from the
// trunk's last, those depths, the sun's arrivals and the stencil, which gives the log of
// the sun's light past its single scatter per unit irradiance. The sky's light owes nothing to the sun's shadow,
// which would move it as the shadow of a far cloud comes and goes.
public static const uint VIEW_SUN_DEPTHS = 2;
// What the head reads besides of the depth to the sun: the sun's beam at the point and the
// beam times that depth, the chances that its light arrives after no scatter and after
// one. The depth's own input, log(1 + share depth), hardly moves under a depth of 1,
// where towards the sun the light past the single scatter falls to nothing.
static const uint VIEW_SUN_ARRIVALS = 2;
// python/clouds/light_network's clamp of the outputs.
static const float VIEW_OUTPUT_MIN = -14.0;
static const float VIEW_OUTPUT_MAX = 6.0;
static const uint VIEW_OWN_CHUNK = 32;
static const uint VIEW_TRUNK_STENCIL_CHUNK = 16;
static const uint VIEW_SUN_STENCIL_CHUNK = 32;
public static const uint VIEW_GROUP_THREADS = 128;
// The sky's and the sun's rows, padded to what the tensor cores take.
static const uint VIEW_SKY_ROWS = (SKY_NODES + 15) / 16 * 16;
static const uint VIEW_SUN_ROWS = 16;
static const uint VIEW_SUN_FLOATS = VIEW_SUN_DEPTHS + VIEW_SUN_ARRIVALS;
// Self-describing header packed at offset 0 of `view_weights` (see `LightNetwork.zig`).
static const uint VIEW_HDR_TRUNK_OWN = 0;
static const uint VIEW_HDR_TRUNK_BIAS = 1;
// An entry per level.
static const uint VIEW_HDR_TRUNK_STENCIL = 2;
static const uint VIEW_HDR_HIDDEN_0 = VIEW_HDR_TRUNK_STENCIL + VIEW_LEVELS;
static const uint VIEW_HDR_HIDDEN_0_BIAS = VIEW_HDR_HIDDEN_0 + 1;
static const uint VIEW_HDR_HIDDEN_1 = VIEW_HDR_HIDDEN_0 + 2;
static const uint VIEW_HDR_HIDDEN_1_BIAS = VIEW_HDR_HIDDEN_0 + 3;
static const uint VIEW_HDR_SKY = VIEW_HDR_HIDDEN_0 + 4;
static const uint VIEW_HDR_SKY_BIAS = VIEW_HDR_HIDDEN_0 + 5;
static const uint VIEW_HDR_SUN_TRUNK = VIEW_HDR_HIDDEN_0 + 6;
static const uint VIEW_HDR_SUN_TRUNK_BIAS = VIEW_HDR_HIDDEN_0 + 7;
// An entry per level.
static const uint VIEW_HDR_SUN_STENCIL = VIEW_HDR_HIDDEN_0 + 8;
static const uint VIEW_HDR_SUN_DEPTHS = VIEW_HDR_SUN_STENCIL + VIEW_LEVELS;
static const uint VIEW_HDR_SUN_LAST = VIEW_HDR_SUN_DEPTHS + 1;
static const uint VIEW_HDR_SUN_LAST_BIAS = VIEW_HDR_SUN_DEPTHS + 2;
static const uint VIEW_HDR_WORDS = VIEW_HDR_SUN_DEPTHS + 3;
static const uint VIEW_NORM_AT = 128;

// Workgroup-shared caches populated once per workgroup before any thread returns, plus
// bank-conflict-free per-thread staging `s_level_packed` (4 KB) so rolled stencil loops
// never dynamically index a `CoopVec` (eliminating local-memory stack spills and freeing
// `level_chunk` VGPRs across all 98 3D texture taps).
static groupshared uint s_view_hdr[VIEW_HDR_WORDS];
// Per input its mean, its scale, and what a stencil tap is squashed by, 0 for none.
static groupshared float3 s_view_norm[VIEW_INPUTS];
static groupshared float s_sun_depths_w[VIEW_SUN_FLOATS * VIEW_WIDTH];
static groupshared float3 s_air_coeff[4];
static groupshared uint s_view_brick_rows[2 * BRICK_CASCADES_MAX];
static groupshared float s_cascade_edge[BRICK_CASCADES_MAX];
static groupshared float s_cascade_inv_edge[BRICK_CASCADES_MAX];
static groupshared float s_cascade_log2_edge[BRICK_CASCADES_MAX];
static groupshared float3 s_cascade_lo[BRICK_CASCADES_MAX];
static groupshared float3 s_cascade_hi[BRICK_CASCADES_MAX];
static groupshared float2 s_sun_shadow_band;
static groupshared uint s_view_has_pending;
static groupshared half s_level_half[32][VIEW_GROUP_THREADS];

public void load_view_network_shared(uint thread_index, uint group_size, uint pending_remaining)
{
    uint sun_depths_at = view_weights.Load<uint>(4 * VIEW_HDR_SUN_DEPTHS);
    for (uint i = thread_index; i < VIEW_HDR_WORDS; i += group_size)
        s_view_hdr[i] = view_weights.Load<uint>(4 * i);
    for (uint i = thread_index; i < VIEW_INPUTS; i += group_size)
        s_view_norm[i] = view_weights.Load<float4>(VIEW_NORM_AT + 16 * i).xyz;
    for (uint i = thread_index; i < VIEW_SUN_FLOATS * VIEW_WIDTH; i += group_size)
        s_sun_depths_w[i] = view_weights.Load<float>(sun_depths_at + 4 * i);
    for (uint i = thread_index; i < 4; i += group_size)
        s_air_coeff[i] = bench_air.Load(int3(int(i), int(AIR_COEFFICIENTS_ROW), 0)).rgb;
    for (uint i = thread_index; i < 2 * BRICK_CASCADES_MAX; i += group_size)
        s_view_brick_rows[i] = i < 2 * bricks.size.y ? brick_rows[i] : 0u;
    for (uint i = thread_index; i < BRICK_CASCADES_MAX; i += group_size)
    {
        uint c = min(i, bricks.size.y - 1);
        float edge = brick_edge(c);
        float3 lo = bricks.corners[c].xyz;
        s_cascade_edge[i] = edge;
        s_cascade_inv_edge[i] = 1.0 / edge;
        s_cascade_log2_edge[i] = log2(edge);
        s_cascade_lo[i] = lo;
        s_cascade_hi[i] = lo + edge * float3(bricks.extent.xyz);
    }
    if (thread_index == 0)
    {
        s_sun_shadow_band = float2(sun_shadow_band[0], sun_shadow_band[1]);
        s_view_has_pending = pending_remaining != 0 ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
}

float3 view_sun_irradiance(float3 world_pos, float3 sun_dir)
{
    ColumnDensity col = ColumnDensity(column_density_lut, world_pos, sun_dir);
    if (!col.visible)
        return 0.0;
    float3 depth = s_air_coeff[AIR_RAYLEIGH] * col.density.x
                 + s_air_coeff[AIR_MIE] * col.density.y
                 + s_air_coeff[AIR_OZONE] * col.density.z;
    return s_air_coeff[AIR_SUN] * exp(-depth);
}

public float3 view_cascade_corner(uint cascade)
{
    return s_cascade_lo[cascade];
}

public float view_cascade_edge(uint cascade)
{
    return s_cascade_edge[cascade];
}

public float view_cascade_inv_edge(uint cascade)
{
    return s_cascade_inv_edge[cascade];
}

public float2 view_sun_shadow_band()
{
    return s_sun_shadow_band;
}

public bool view_has_pending()
{
    return s_view_has_pending != 0;
}

public uint2 view_brick_rows(uint cascade)
{
    return uint2(s_view_brick_rows[2 * cascade], s_view_brick_rows[2 * cascade + 1]);
}

public uint view_cascade_of(float3 pos, uint hint)
{
    bool has_pending = s_view_has_pending != 0;
    uint c = min(hint, bricks.size.y - 1);
    while (c > 0 && all(pos >= s_cascade_lo[c - 1] && pos < s_cascade_hi[c - 1]))
        c--;
    while (c < bricks.size.y && !all(pos >= s_cascade_lo[c] && pos < s_cascade_hi[c]))
        c++;
    if (has_pending)
    {
        while (c + 1 < bricks.size.y && group_pending(c, pos))
        {
            c++;
            while (c < bricks.size.y && !all(pos >= s_cascade_lo[c] && pos < s_cascade_hi[c]))
                c++;
        }
    }
    return c;
}

// A hidden layer's activation, x times the logistic of x, evaluated in FP32 element-by-element
// without materializing a 64-VGPR `CoopVec<float, 64>` register vector.
CoopVec<half, VIEW_WIDTH> silu_half(CoopVec<half, VIEW_WIDTH> sums)
{
    CoopVec<half, VIEW_WIDTH> out;
    [ForceUnroll]
    for (uint i = 0; i < VIEW_WIDTH; i++)
    {
        float x = float(sums[i]);
        out[i] = half(x / (1.0 + exp(-x)));
    }
    return out;
}

// Input `input` of the network at `value`, scaled from the workgroup's shared mean and scale.
half view_input_shared(uint input, float value)
{
    float2 ns = s_view_norm[input].xy;
    return half((value - ns.x) * ns.y);
}

// A stencil tap's input. Where the fit squashes its level by s it reads v / (v + s): `value`
// itself far under s and never past 1, so that a sky denser than any fitted to reads
// little past the densest of them.
half view_tap_shared(uint input, float value)
{
    float3 ns = s_view_norm[input];
    float read = ns.z > 0.0 ? value / (value + ns.z) : value;
    return half((read - ns.x) * ns.y);
}

static const float INV_SQRT3 = 0.5773502691896258;

float3 stencil_dir_fast(uint d, float3 ax0, float3 ax2)
{
    float3 ax1 = frame.sun_direction.xyz;
    switch (d)
    {
    case 0: return ax0;
    case 1: return -ax0;
    case 2: return ax1;
    case 3: return -ax1;
    case 4: return ax2;
    case 5: return -ax2;
    default:
    {
        uint corner = d - 6;
        return (((corner & 1u) != 0 ? -ax0 : ax0)
            + ((corner & 2u) != 0 ? -ax1 : ax1)
            + ((corner & 4u) != 0 ? -ax2 : ax2)) * INV_SQRT3;
    }
    }
}

uint pack_half2(half lo, half hi)
{
    return uint(asuint16(lo)) | (uint(asuint16(hi)) << 16);
}

// Full view-network radiance (sun multiple-scatter + sky + optional spatial sky probes)
// at `pos` in `cascade`, streaming each stencil level through bank-conflict-free
// `s_level_packed` into InferencingOptimal CoopVec matrices with a 64-VGPR CoopVec
// footprint and zero dynamic CoopVec indexing.
// Requires `load_view_network_shared` to have been called by the workgroup.
public float3 view_light_radiance(uint thread_index, float3 pos, float3 view, uint cascade, float towards, float past, float onward, float density)
{
    towards = isfinite(towards) ? max(towards, 0.0) : 16384.0;
    past = isfinite(past) ? max(past, 0.0) : 0.0;
    float safe_onward = isfinite(onward) ? clamp(onward, 0.0, 64.0) : 64.0;
    float g = cloud_phase_mean_cosine(true);
    float share = 1.0 - g;
    float transport = share * bench.medium.x * bench.origin.w;

    CoopVec<half, VIEW_OWN_CHUNK> own_chunk = CoopVec<half, VIEW_OWN_CHUNK>(half(0.0));
    own_chunk[0] = view_input_shared(2, density);
    own_chunk[1] = view_input_shared(3, frame.sun_direction.y);
    own_chunk[2] = view_input_shared(4, log(1.0 + s_cascade_edge[cascade] / float(BRICK_VOXELS) * transport));
    own_chunk[3] = view_input_shared(5, frame.sun_direction.x);
    own_chunk[4] = view_input_shared(6, frame.sun_direction.z);

    float cos_view = dot(view, frame.sun_direction.xyz);
    own_chunk[5] = view_input_shared(NETWORK_OWN, cos_view);
    own_chunk[6] = view_input_shared(NETWORK_OWN + 1, view.y);
    float3 seen = float3(sqrt(saturate(1.0 - cos_view * cos_view)), cos_view, 0.0);
    [ForceUnroll]
    for (uint d = 0; d < STENCIL_DIRECTIONS; d++)
    {
        float3 tap = stencil_direction(d);
        own_chunk[7 + d] = view_input_shared(NETWORK_OWN + 2 + VIEW_STENCIL_VALUES + d, log(1.0 + hg_phase(tap.y, g) * hg_phase(dot(seen, tap), g)));
    }
    float3x3 axes = stencil_frame(frame.sun_direction.xyz, view);
    own_chunk[21] = view_input_shared(VIEW_INPUTS - VIEW_ONWARD_ARRIVALS - 2, axes[0].y);
    own_chunk[22] = view_input_shared(VIEW_INPUTS - VIEW_ONWARD_ARRIVALS - 1, axes[2].y);
    float behind = exp(-safe_onward);
    own_chunk[23] = view_input_shared(VIEW_INPUTS - 2, behind);
    own_chunk[24] = view_input_shared(VIEW_INPUTS - 1, safe_onward * behind);

    CoopVec<half, VIEW_WIDTH> sums = coopVecMatMulAdd<half, VIEW_WIDTH, VIEW_OWN_CHUNK>(
        own_chunk, CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_TRUNK_OWN],
        CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_TRUNK_BIAS],
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.InferencingOptimal, false, 0);

    float3x3 anchored = stencil_frame(frame.sun_direction.xyz, float3(0.0, 1.0, 0.0));

    // Uniform expressions kept in hardware Uniform Registers (`UR`) rather than `groupshared` LDS.
    bool narrow = (bench.options.z & CLOUD_BENCH_NARROW_PYRAMID) == 0;
    uint3 ext = bricks.extent.xyz;
    float3 inv_ext = 1.0 / float3(ext);
    float3 inv_tex_size = 1.0 / float3(2 * ext.x, ext.y, ext.z * bricks.size.y);
    float3 inv_traced_tex = traced_inv_texels();
    float inv_sun_l1 = 1.0 / max(dot(abs(frame.sun_direction.xyz), 1.0), 1e-6);
    uint top = pyramid_levels() - 1;
    float base_reach = STENCIL_NEAREST * float(1u << VIEW_FIRST_LEVEL) / transport;
    float base_log2 = log2(base_reach);
    float outer_edge = brick_edge(bricks.size.y - 1);

    // Exact Chebyshev radius around `pos` guaranteed to remain inside `cascade` and outside `cascade - 1`.
    float safe_clear = -1.0;
    if (s_view_has_pending == 0)
    {
        float3 d_out = min(pos - s_cascade_lo[cascade], s_cascade_hi[cascade] - pos);
        float clear_out = min(d_out.x, min(d_out.y, d_out.z));
        float clear_in = FLOAT_MAX;
        if (cascade > 0)
        {
            float3 d_in = max(max(s_cascade_lo[cascade - 1] - pos, pos - s_cascade_hi[cascade - 1]), 0.0);
            clear_in = max(d_in.x, max(d_in.y, d_in.z));
        }
        safe_clear = min(clear_out, clear_in) * 0.999f - 1e-3f;
    }

    uint near = cascade;
    CoopVec<half, VIEW_WIDTH> sun_stencil = CoopVec<half, VIEW_WIDTH>(half(0.0));
    for (uint l = 0; l < VIEW_LEVELS; l++)
    {
        float far = base_reach * float(1u << l);
        float log2_far = base_log2 + float(l);
        bool can_narrow = narrow && (VIEW_FIRST_LEVEL + l < STENCIL_WIDE_LEVEL) && (far < outer_edge);
        uint input_base = NETWORK_OWN + 2 + l * VIEW_LEVEL_INPUTS;
        float2 summed = 0.0;
        bool turns = VIEW_FIRST_LEVEL + l < STENCIL_ANCHOR_LEVEL;
        float3 ax0 = turns ? axes[0] : anchored[0];
        float3 ax2 = turns ? axes[2] : anchored[2];

        for (uint d = 0; d < STENCIL_DIRECTIONS; d++)
        {
            float3 tap = pos + far * stencil_dir_fast(d, ax0, ax2);
            uint c = (far < safe_clear) ? cascade : view_cascade_of(tap, near);
            near = min(c, bricks.size.y - 1);
            float2 read = 0.0;
            if (c < bricks.size.y)
            {
                float3 corner = s_cascade_lo[c];
                float inv_edge = s_cascade_inv_edge[c];
                if (!can_narrow || far >= s_cascade_edge[c])
                    read = pyramid_reads_cell((tap - corner) * inv_edge, clamp(log2_far - s_cascade_log2_edge[c], 0.0, float(top)), c, inv_ext, inv_tex_size, top);
                else
                    read = brick_point_density_and_sun_simple(tap, c, corner, inv_edge, view_brick_rows(c), share, inv_sun_l1, inv_traced_tex);
            }
            summed += read;
            s_level_half[d][thread_index] = view_tap_shared(input_base + 2 * d, read.x);
            s_level_half[16 + d][thread_index] = view_tap_shared(input_base + 2 * d + 1, read.y);
        }

        half h_blur = view_input_shared(input_base + 2 * STENCIL_DIRECTIONS, saturate(summed.y / max(summed.x, BLURRED_DENSITY_MIN)));

        CoopVec<half, VIEW_TRUNK_STENCIL_CHUNK> trunk_chunk;
        CoopVec<half, VIEW_SUN_STENCIL_CHUNK> level_chunk;
        [ForceUnroll]
        for (uint d = 0; d < STENCIL_DIRECTIONS; d++)
        {
            half hd = s_level_half[d][thread_index];
            trunk_chunk[d] = hd;
            level_chunk[d] = hd;
            level_chunk[16 + d] = s_level_half[16 + d][thread_index];
        }
        trunk_chunk[14] = h_blur;
        trunk_chunk[15] = half(0.0);
        level_chunk[14] = h_blur;
        level_chunk[15] = half(0.0);
        level_chunk[30] = half(0.0);
        level_chunk[31] = half(0.0);

        sums = sums + coopVecMatMul<half, VIEW_WIDTH, VIEW_TRUNK_STENCIL_CHUNK>(
            trunk_chunk, CoopVecComponentType.Float16,
            view_weights, s_view_hdr[VIEW_HDR_TRUNK_STENCIL + l],
            CoopVecComponentType.Float16,
            CoopVecMatrixLayout.InferencingOptimal, false, 0);
        sun_stencil = sun_stencil + coopVecMatMul<half, VIEW_WIDTH, VIEW_SUN_STENCIL_CHUNK>(
            level_chunk, CoopVecComponentType.Float16,
            view_weights, s_view_hdr[VIEW_HDR_SUN_STENCIL + l],
            CoopVecComponentType.Float16,
            CoopVecMatrixLayout.InferencingOptimal, false, 0);
    }

    CoopVec<half, VIEW_WIDTH> layer = silu_half(sums);
    layer = silu_half(coopVecMatMulAdd<half, VIEW_WIDTH, VIEW_WIDTH>(
        layer, CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_HIDDEN_0],
        CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_HIDDEN_0_BIAS],
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.InferencingOptimal, false, 0));
    layer = silu_half(coopVecMatMulAdd<half, VIEW_WIDTH, VIEW_WIDTH>(
        layer, CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_HIDDEN_1],
        CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_HIDDEN_1_BIAS],
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.InferencingOptimal, false, 0));

    float3 world = bench.origin.xyz + pos * bench.origin.w;
    float world_r = length(world);
    float3 sky_lit = 0.0;
    if ((bench.options.z & CLOUD_BENCH_SKY) != 0)
    {
        float local_mu_s = dot(world, frame.sun_direction.xyz) / max(world_r, 1.0);
        float local_alt = max(world_r - PLANET_RADIUS, 0.0);
        float2 sky_uv = sky_table_uv(local_mu_s, local_alt);
        bool do_spatial_sky = (bench.options.z & CLOUD_BENCH_SPATIAL_SKY) != 0;
        CoopVec<half, VIEW_SKY_ROWS> nodes = coopVecMatMulAdd<half, VIEW_SKY_ROWS, VIEW_WIDTH>(
            layer, CoopVecComponentType.Float16,
            view_weights, s_view_hdr[VIEW_HDR_SKY],
            CoopVecComponentType.Float16,
            view_weights, s_view_hdr[VIEW_HDR_SKY_BIAS],
            CoopVecComponentType.Float16,
            CoopVecMatrixLayout.InferencingOptimal, false, 0);
        if (!do_spatial_sky)
        {
            [ForceUnroll]
            for (uint node = 0; node < SKY_NODES; node++)
            {
                float v = float(nodes[node]);
                float w = isfinite(v) ? exp(clamp(v, VIEW_OUTPUT_MIN, VIEW_OUTPUT_MAX)) : 0.0;
                sky_lit += w * bench_sky_nodes_table.SampleLevel(linear_clamp, float3(sky_uv, float(node)), 0.0).rgb;
            }
            sky_lit = max(sky_lit, 0.0);
        }
        else
        {
            SkyProbeLookup probe = SkyProbeLookup(pos, cascade, s_sun_shadow_band);
            if (probe.blend > 0.0)
            {
                [ForceUnroll]
                for (uint node = 0; node < SKY_NODES; node++)
                {
                    float v = float(nodes[node]);
                    float w = isfinite(v) ? exp(clamp(v, VIEW_OUTPUT_MIN, VIEW_OUTPUT_MAX)) : 0.0;
                    float2 uv = probe.node_luminance(node);
                    float ratio = uv.x > 1e-7 ? saturate(uv.y / uv.x) : 1.0;
                    sky_lit += (w * ratio) * bench_sky_nodes_table.SampleLevel(linear_clamp, float3(sky_uv, float(node)), 0.0).rgb;
                }
            }
            else
            {
                [ForceUnroll]
                for (uint node = 0; node < SKY_NODES; node++)
                {
                    float v = float(nodes[node]);
                    float w = isfinite(v) ? exp(clamp(v, VIEW_OUTPUT_MIN, VIEW_OUTPUT_MAX)) : 0.0;
                    float2 uv = probe.node_luminance_unblended(node);
                    float ratio = uv.x > 1e-7 ? saturate(uv.y / uv.x) : 1.0;
                    sky_lit += (w * ratio) * bench_sky_nodes_table.SampleLevel(linear_clamp, float3(sky_uv, float(node)), 0.0).rgb;
                }
            }
            sky_lit = max(sky_lit, 0.0);
        }
    }

    CoopVec<half, VIEW_WIDTH> sun_trunk = coopVecMatMulAdd<half, VIEW_WIDTH, VIEW_WIDTH>(
        layer, CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_SUN_TRUNK],
        CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_SUN_TRUNK_BIAS],
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.InferencingOptimal, false, 0);
    float own0 = log(1.0 + share * towards);
    float own1 = log(1.0 + share * past);
    float safe_towards = min(towards, 64.0);
    float beam = exp(-safe_towards);
    float sh0 = float(view_input_shared(0, own0));
    float sh1 = float(view_input_shared(1, own1));
    float sh2 = beam;
    float sh3 = safe_towards * beam;
    CoopVec<half, VIEW_WIDTH> sun_layer;
    [ForceUnroll]
    for (uint o = 0; o < VIEW_WIDTH; o++)
    {
        float s = float(sun_stencil[o]) + float(sun_trunk[o])
            + s_sun_depths_w[0 * VIEW_WIDTH + o] * sh0
            + s_sun_depths_w[1 * VIEW_WIDTH + o] * sh1
            + s_sun_depths_w[2 * VIEW_WIDTH + o] * sh2
            + s_sun_depths_w[3 * VIEW_WIDTH + o] * sh3;
        sun_layer[o] = half(s / (1.0 + exp(-s)));
    }
    CoopVec<half, VIEW_SUN_ROWS> sun = coopVecMatMulAdd<half, VIEW_SUN_ROWS, VIEW_WIDTH>(
        sun_layer, CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_SUN_LAST],
        CoopVecComponentType.Float16,
        view_weights, s_view_hdr[VIEW_HDR_SUN_LAST_BIAS],
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.InferencingOptimal, false, 0);
    float sun_val = float(sun[0]);
    float sun_weight = isfinite(sun_val) ? exp(clamp(sun_val, VIEW_OUTPUT_MIN, VIEW_OUTPUT_MAX)) : 0.0;
    float3 local_sun = (bench.options.z & CLOUD_BENCH_SUN) != 0
        ? view_sun_irradiance(world, frame.sun_direction.xyz)
        : float3(0.0);
    return local_sun * sun_weight + sky_lit;
}
