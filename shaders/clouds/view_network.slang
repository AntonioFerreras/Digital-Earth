// The view network (src/render/clouds/ViewNetwork.zig, python/clouds/light_network): the
// light a point of the clouds scatters towards the camera past the sun's single scatter,
// from a stencil of the cloud about it turned with the sun and the view (Hu et al.
// 2023's MRPNN reads the cloud so). Its lengths are in transport mean free paths.

import clouds.bench_frame;
import atmosphere.phase;
import clouds.brick_map;
import clouds.light_network;
import shared.bindings;
import shared.uniforms;

// The stencil's levels, each's taps twice as far out as the last's from STENCIL_NEAREST
// transport mean free paths, and each tap's box as wide as the tap lies far: at every
// level the axes and the cube's diagonals of a frame turned with the sun as its y and
// the view's part across the sun as its x, so that one stencil serves every sun and view.
public static const uint STENCIL_LEVELS = 10;
public static const float STENCIL_NEAREST = 0.5;
public static const uint STENCIL_DIRECTIONS = 14;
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
// brick of the tap's cascade or wider reads the pyramid; a narrower one, which it would
// blur past its width, the tap itself, its beam to the sun walked or read from its
// brick's lattice (CLOUD_BENCH_NARROW_SUN_LATTICE), or none of the cloud where the tap
// is air; with MIPS, the bricks' mips (`mip_reads_in`).
public void stencil_reads<let MIPS : bool>(float3 pos, float3 view, uint first, out float reads[STENCIL_VALUES])
{
    float3 sun = frame.sun_direction.xyz;
    float3x3 axes = stencil_frame(sun, view);
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float full = bench.medium.x * bench.origin.w;
    bool lattice = (bench.options.z & CLOUD_BENCH_NARROW_SUN_LATTICE) != 0;
    bool narrow = (bench.options.z & CLOUD_BENCH_NARROW_PYRAMID) == 0;
    // Each tap's cascade is searched for from the last tap's.
    uint near = 0;
    for (uint level = first; level < STENCIL_LEVELS; level++)
    {
        float far = stencil_reach(level);
        for (uint d = 0; d < STENCIL_DIRECTIONS; d++)
        {
            float3 tap = pos + far * mul(stencil_direction(d), axes);
            uint value = 2 * ((level - first) * STENCIL_DIRECTIONS + d);
            uint cascade = cascade_of(tap, near);
            near = min(cascade, bricks.size.y - 1);
            float2 read = 0.0;
            // Wide stencil levels (>= 7: 64-256 transport mean free paths) were fitted to
            // pyramid averages whose std is ~0.001-0.002 (normalization scale up to 1000x).
            // In coarse cascades (4-6) where `brick_edge(cascade)` exceeds `far`, falling
            // back to an unblurred single-point sample feeds raw voxel density (~0.2) into
            // a 1000x-scaled input (z ~ +95), blowing up the sun head into bright spots.
            if (cascade < bricks.size.y && (far >= brick_edge(cascade) || level >= 7 || !narrow))
                read = pyramid_reads_in(tap, far, cascade);
            else if (MIPS && cascade < bricks.size.y)
                read = mip_reads_in(tap, far, cascade);
            else if (cascade < bricks.size.y)
            {
                BrickWalk walk = BrickWalk(tap, cascade);
                if (!walk.air())
                {
                    float depth = lattice ? walk.lattice_sun_depth(tap, BEAM_DEPTH_MAX) : walk.sun_depth(tap, full, BEAM_DEPTH_MAX, 0.5);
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
static const uint VIEW_LEVELS = STENCIL_LEVELS - VIEW_FIRST_LEVEL;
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
static const uint VIEW_CHUNK = 32;
// The sky's and the sun's rows, padded to what the tensor cores take.
static const uint VIEW_SKY_ROWS = (SKY_NODES + 15) / 16 * 16;
static const uint VIEW_SUN_ROWS = 16;
static const uint VIEW_MATRIX_ALIGN = 64;
static const uint VIEW_NORM_BYTES = (2 * VIEW_INPUTS * 4 + VIEW_MATRIX_ALIGN - 1) / VIEW_MATRIX_ALIGN * VIEW_MATRIX_ALIGN;
static const uint VIEW_CHUNK_BYTES = VIEW_WIDTH * VIEW_CHUNK * 2;
static const uint VIEW_FIRST_BIAS_AT = VIEW_NORM_BYTES + (VIEW_LEVELS + 1) * VIEW_CHUNK_BYTES;
static const uint VIEW_HIDDEN_AT = VIEW_FIRST_BIAS_AT + VIEW_WIDTH * 2;
static const uint VIEW_HIDDEN_BYTES = (VIEW_WIDTH + 1) * VIEW_WIDTH * 2;
static const uint VIEW_SKY_AT = VIEW_HIDDEN_AT + (VIEW_LAYERS - 1) * VIEW_HIDDEN_BYTES;
static const uint VIEW_SUN_AT = (VIEW_SKY_AT + (VIEW_WIDTH + 1) * VIEW_SKY_ROWS * 2 + VIEW_MATRIX_ALIGN - 1) / VIEW_MATRIX_ALIGN * VIEW_MATRIX_ALIGN;
// The sun's head's weights from the stencil, a chunk per level as the first layer's.
static const uint VIEW_SUN_STENCIL_AT = VIEW_SUN_AT + VIEW_HIDDEN_BYTES;
// The sun's head's weights from the two depths and then the arrivals, which it takes
// unscaled: floats, by value then output.
static const uint VIEW_SUN_DEPTHS_AT = VIEW_SUN_STENCIL_AT + VIEW_LEVELS * VIEW_CHUNK_BYTES;
static const uint VIEW_SUN_LAST_AT = VIEW_SUN_DEPTHS_AT + (VIEW_SUN_DEPTHS + VIEW_SUN_ARRIVALS) * VIEW_WIDTH * 4;

// A hidden layer's activation, x times the logistic of x (docs/research/20261127-light-network.md,
// "The hidden layers' activation").
CoopVec<half, VIEW_WIDTH> silu(CoopVec<float, VIEW_WIDTH> sums)
{
    CoopVec<half, VIEW_WIDTH> out;
    [ForceUnroll]
    for (uint i = 0; i < VIEW_WIDTH; i++)
        out[i] = half(sums[i] / (1.0 + exp(-sums[i])));
    return out;
}

// Input `input` of the network at `value`, scaled as it was fitted.
half view_input(uint input, float value)
{
    return half((value - view_weights.Load<float>(4 * input)) * view_weights.Load<float>(4 * (VIEW_INPUTS + input)));
}

// The light a point of `cascade` scatters towards the camera along `view` past the sun's
// single scatter, per unit scattering coefficient: the sun's per unit irradiance, and
// in `sky` the sky's per unit radiance at each of its nodes. `towards` and `past` are
// the optical depths from the point to the sun and on past it from the sun, `onward` the
// one along the view behind the point, `density` the cloud's there. MIPS is
// `stencil_reads`'.
public float view_light<let MIPS : bool>(float3 pos, float3 view, uint cascade, float towards, float past, float onward, float density, out float sky[SKY_NODES])
{
    towards = isfinite(towards) ? max(towards, 0.0) : 16384.0;
    past = isfinite(past) ? max(past, 0.0) : 0.0;
    float safe_onward = isfinite(onward) ? clamp(onward, 0.0, 64.0) : 64.0;
    CoopVec<half, VIEW_CHUNK> chunk = CoopVec<half, VIEW_CHUNK>(half(0.0));
    float own[NETWORK_INPUTS];
    own_reads(own, float2(towards, past), density, cascade);
    [ForceUnroll]
    for (uint i = 0; i < NETWORK_OWN; i++)
        chunk[i] = view_input(i, own[i]);
    float cos_view = dot(view, frame.sun_direction.xyz);
    chunk[NETWORK_OWN] = view_input(NETWORK_OWN, cos_view);
    chunk[NETWORK_OWN + 1] = view_input(NETWORK_OWN + 1, view.y);
    // In the stencil's frame the sun is y and the view lies across it along x.
    float3 seen = float3(sqrt(saturate(1.0 - cos_view * cos_view)), cos_view, 0.0);
    float g = cloud_phase_mean_cosine(true);
    [ForceUnroll]
    for (uint d = 0; d < STENCIL_DIRECTIONS; d++)
    {
        float3 tap = stencil_direction(d);
        chunk[NETWORK_OWN + 2 + d] = view_input(NETWORK_OWN + 2 + VIEW_STENCIL_VALUES + d, log(1.0 + hg_phase(tap.y, g) * hg_phase(dot(seen, tap), g)));
    }
    float3x3 axes = stencil_frame(frame.sun_direction.xyz, view);
    chunk[NETWORK_OWN + 2 + STENCIL_DIRECTIONS] = view_input(VIEW_INPUTS - VIEW_ONWARD_ARRIVALS - 2, axes[0].y);
    chunk[NETWORK_OWN + 3 + STENCIL_DIRECTIONS] = view_input(VIEW_INPUTS - VIEW_ONWARD_ARRIVALS - 1, axes[2].y);
    float behind = exp(-safe_onward);
    chunk[NETWORK_OWN + 4 + STENCIL_DIRECTIONS] = view_input(VIEW_INPUTS - 2, behind);
    chunk[NETWORK_OWN + 5 + STENCIL_DIRECTIONS] = view_input(VIEW_INPUTS - 1, safe_onward * behind);
    // The tensor cores give half floats, so the first layer's chunks are summed as floats.
    CoopVec<float, VIEW_WIDTH> sums = CoopVec<float, VIEW_WIDTH>(coopVecMatMulAdd<half, VIEW_WIDTH, VIEW_CHUNK>(chunk, CoopVecComponentType.Float16, view_weights, VIEW_NORM_BYTES, CoopVecComponentType.Float16, view_weights, VIEW_FIRST_BIAS_AT, CoopVecComponentType.Float16, CoopVecMatrixLayout.RowMajor, false, VIEW_CHUNK * 2));
    // The stencil is read whole before the tensor cores take it, as they run the
    // threads of a wave together and its walks part them.
    float reads[STENCIL_VALUES];
    stencil_reads<MIPS>(pos, view, VIEW_FIRST_LEVEL, reads);
    // The sun's head's part from the stencil, summed as half floats: floats would hold
    // twice the registers through the trunk's layers, and the light does not tell them apart.
    CoopVec<half, VIEW_WIDTH> sun_stencil = CoopVec<half, VIEW_WIDTH>(half(0.0));
    for (uint level = 0; level < VIEW_LEVELS; level++)
    {
        chunk = CoopVec<half, VIEW_CHUNK>(half(0.0));
        uint input = NETWORK_OWN + 2 + level * VIEW_LEVEL_INPUTS;
        uint read = 2 * level * STENCIL_DIRECTIONS;
        float2 summed = 0.0;
        [ForceUnroll]
        for (uint i = 0; i < 2 * STENCIL_DIRECTIONS; i++)
        {
            chunk[i] = view_input(input + i, reads[read + i]);
            summed[i % 2] += reads[read + i];
        }
        chunk[2 * STENCIL_DIRECTIONS] = view_input(input + 2 * STENCIL_DIRECTIONS, saturate(summed.y / max(summed.x, BLURRED_DENSITY_MIN)));
        sums = sums + CoopVec<float, VIEW_WIDTH>(coopVecMatMul<half, VIEW_WIDTH, VIEW_CHUNK>(chunk, CoopVecComponentType.Float16, view_weights, VIEW_NORM_BYTES + (level + 1) * VIEW_CHUNK_BYTES, CoopVecComponentType.Float16, CoopVecMatrixLayout.RowMajor, false, VIEW_CHUNK * 2));
        sun_stencil = sun_stencil + coopVecMatMul<half, VIEW_WIDTH, VIEW_CHUNK>(chunk, CoopVecComponentType.Float16, view_weights, VIEW_SUN_STENCIL_AT + level * VIEW_CHUNK_BYTES, CoopVecComponentType.Float16, CoopVecMatrixLayout.RowMajor, false, VIEW_CHUNK * 2);
    }
    CoopVec<half, VIEW_WIDTH> layer = silu(sums);
    [ForceUnroll]
    for (uint hidden = 1; hidden < VIEW_LAYERS; hidden++)
    {
        uint at = VIEW_HIDDEN_AT + (hidden - 1) * VIEW_HIDDEN_BYTES;
        CoopVec<half, VIEW_WIDTH> next = coopVecMatMulAdd<half, VIEW_WIDTH, VIEW_WIDTH>(layer, CoopVecComponentType.Float16, view_weights, at, CoopVecComponentType.Float16, view_weights, at + VIEW_WIDTH * VIEW_WIDTH * 2, CoopVecComponentType.Float16, CoopVecMatrixLayout.RowMajor, false, VIEW_WIDTH * 2);
        layer = silu(CoopVec<float, VIEW_WIDTH>(next));
    }
    CoopVec<half, VIEW_SKY_ROWS> nodes = coopVecMatMulAdd<half, VIEW_SKY_ROWS, VIEW_WIDTH>(layer, CoopVecComponentType.Float16, view_weights, VIEW_SKY_AT, CoopVecComponentType.Float16, view_weights, VIEW_SKY_AT + VIEW_SKY_ROWS * VIEW_WIDTH * 2, CoopVecComponentType.Float16, CoopVecMatrixLayout.RowMajor, false, VIEW_WIDTH * 2);
    [ForceUnroll]
    for (uint node = 0; node < SKY_NODES; node++)
    {
        float v = float(nodes[node]);
        sky[node] = isfinite(v) ? exp(clamp(v, VIEW_OUTPUT_MIN, VIEW_OUTPUT_MAX)) : 0.0;
    }
    CoopVec<float, VIEW_WIDTH> sun_sums = CoopVec<float, VIEW_WIDTH>(sun_stencil) + CoopVec<float, VIEW_WIDTH>(coopVecMatMulAdd<half, VIEW_WIDTH, VIEW_WIDTH>(layer, CoopVecComponentType.Float16, view_weights, VIEW_SUN_AT, CoopVecComponentType.Float16, view_weights, VIEW_SUN_AT + VIEW_WIDTH * VIEW_WIDTH * 2, CoopVecComponentType.Float16, CoopVecMatrixLayout.RowMajor, false, VIEW_WIDTH * 2));
    float safe_towards = min(towards, 64.0);
    float beam = exp(-safe_towards);
    float shadow[VIEW_SUN_DEPTHS + VIEW_SUN_ARRIVALS] = { float(view_input(0, own[0])), float(view_input(1, own[1])), beam, safe_towards * beam };
    [ForceUnroll]
    for (uint value = 0; value < VIEW_SUN_DEPTHS + VIEW_SUN_ARRIVALS; value++)
    {
        [ForceUnroll]
        for (uint o = 0; o < VIEW_WIDTH; o++)
            sun_sums[o] += view_weights.Load<float>(VIEW_SUN_DEPTHS_AT + 4 * (value * VIEW_WIDTH + o)) * shadow[value];
    }
    CoopVec<half, VIEW_WIDTH> sun_layer = silu(sun_sums);
    CoopVec<half, VIEW_SUN_ROWS> sun = coopVecMatMulAdd<half, VIEW_SUN_ROWS, VIEW_WIDTH>(sun_layer, CoopVecComponentType.Float16, view_weights, VIEW_SUN_LAST_AT, CoopVecComponentType.Float16, view_weights, VIEW_SUN_LAST_AT + VIEW_SUN_ROWS * VIEW_WIDTH * 2, CoopVecComponentType.Float16, CoopVecMatrixLayout.RowMajor, false, VIEW_WIDTH * 2);
    float sun_val = float(sun[0]);
    return isfinite(sun_val) ? exp(clamp(sun_val, VIEW_OUTPUT_MIN, VIEW_OUTPUT_MAX)) : 0.0;
}
