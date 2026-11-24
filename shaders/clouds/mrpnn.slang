// The cloud bench's MRPNN light (src/render/CloudBench.zig), after Hu et al. 2023: the
// diffuse light, all but the sun's beam, where the approximation's view scatters
// (modes/cloud_bench.slang), from networks that read the cloud about that point alone,
// in place of the transfer probes, with nothing baked for any cloud but the sun's
// optical depths over the density's levels (modes/cloud_bench_mrpnn.slang). One network
// takes the sun's light past its first scatter, as the approximation marches the sun's
// single scattering exactly, and one the sky's from entry on.
//
// Importing this module declares the networks' globals next to those of
// clouds/bench_volume.slang.

module mrpnn;

import clouds.bench_volume;
import common.constants;
import common.sampling;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

// modes/cloud_bench_sky.slang's: at x 0 the sun's irradiance, from x 1 on the
// harmonics of the sky's radiance; and the sky by direction, for the light.
public Texture2D<float4> bench_sun;
public Texture2D<float4> bench_sky;

// The first `count` volumes' summed mean extinction at `pos` at density level `level`.
public float mean_extinction_volumes(float3 pos, uint level, uint count)
{
    float extinction = 0.0;
    for (uint index = 0; index < count; index++)
    {
        BenchVolume volume = BenchVolume(index);
        float3 q = volume.local(pos);
        if (volume.contains(q))
            extinction += volume.mean_extinction(volume.lods_coordinate(q, level));
    }
    return extinction;
}

float silu(float x)
{
    return x / (1.0 + exp(-x));
}

// Output `row` of the layer of `weights` of `outputs` outputs that starts at `first`,
// of `inputs`.
float network_output<let N : int>(StructuredBuffer<float4> weights, uint first, uint outputs, uint row, float inputs[N])
{
    float4 biases = weights[first + outputs * N / 4 + row / 4];
    float sum = biases[row % 4];
    [unroll]
    for (uint i = 0; i < N; i += 4)
        sum += dot(weights[first + (row * N + i) / 4], float4(inputs[i], inputs[i + 1], inputs[i + 2], inputs[i + 3]));
    return sum;
}

// The sun's optical depth from each cell of the density's levels to the volumes'
// boxes' exit, in `bench_density_lods`'s layout (modes/cloud_bench_mrpnn.slang's
// `bake_sun_depths`), which the sun's network reads.
public Texture3D<float> bench_sun_depths;

// The sun's optical depth from the centre of texel `texel` of `bench_density_lods`'s
// layout to the first `count` volumes' boxes' exit, through the means of its level a
// cell at a time; negative where no volume's level holds the texel.
public float texel_sun_depth(uint3 texel, uint count)
{
    float3 sun = bench_sun_direction();
    for (uint index = 0; index < count; index++)
    {
        BenchVolume volume = BenchVolume(index);
        for (uint level = DENSITY_LOD_FIRST; level <= DENSITY_LOD_LAST; level++)
        {
            uint3 cells = (volume.size + (1u << level) - 1) >> level;
            uint first = volume.lods_slice(level);
            if (texel.z >= first && texel.z < first + cells.z)
            {
                if (any(texel.xy >= cells.xy))
                    return -1.0;
                float cell = volume.voxel * float(1u << level);
                float3 pos = volume.bench_position(volume.grid_min + (float3(texel.xy, texel.z - first) + 0.5) * cell);
                float exit = 0.0;
                for (uint other = 0; other < count; other++)
                {
                    BenchVolume box = BenchVolume(other);
                    exit = max(exit, box.box_range(box.local(pos), box.local_direction(sun)).y);
                }
                float depth = 0.0;
                for (float t = 0.0; t < exit; t += cell)
                    depth += mean_extinction_volumes(pos + (t + 0.5 * cell) * sun, level, count) * cell;
                return depth;
            }
        }
    }
    return -1.0;
}

// The mean extinction and the sun's optical depth at `pos` over the cells of 2^level
// voxels, of the first of the first `count` volumes whose box holds it, `lone` where it
// is the only one, none outside every box: both from one texture coordinate.
float2 stencil_read(float3 pos, uint level, uint count, BenchVolume lone)
{
    for (uint index = 0; index < count; index++)
    {
        BenchVolume volume = lone;
        if (count > 1)
            volume = BenchVolume(index);
        float3 q = volume.local(pos);
        if (volume.contains(q))
        {
            float3 coordinate = volume.lods_coordinate(q, level);
            return float2(volume.mean_extinction(coordinate), bench_sun_depths.SampleLevel(linear_clamp, coordinate, 0.0));
        }
    }
    return 0.0;
}

// The network that takes the sun's light, Hu et al. 2023's MRPNN, which adds the sun's
// transmittance to Kallweit et al. 2017's hierarchical density stencil; trained by
// python/clouds/sun_network (train.py's `stencil`) against the fluence and flux of
// photons traced through four clouds under 21 suns and extinctions. At each density
// level, finest first, a grid of
// STENCIL_SIDE^2 (STENCIL_AWAY + 1 + STENCIL_TOWARDS) points a cell of that level apart,
// in a frame whose z is the sun's direction and whose x is turned about it by a draw,
// each read for the log of one plus its cell's optical depth and of one plus the sun's
// optical depth there; each level's reads and the blocks' sum so far pass through a
// residual block of STENCIL_WIDTH, the sum then through two layers to the log2 of the
// fluence and, in the frame, a vector v whose v / (1 + |v|) is the flux over the
// fluence, below one as no flux exceeds its fluence. Its loops unroll, so that the
// layers' values stay in registers rather than local memory.
//
// Per layer, its weights row by row, then its biases padded to a whole vector, four to
// a vector (src/render/stencil_network.zig): every row starts a vector, as every layer
// takes a multiple of four inputs; but for each block's first layer, column by column
// and then its biases, which the shader adds in as its inputs come rather than hold
// them all.
public StructuredBuffer<float4> bench_stencil_network;
static const uint STENCIL_ACROSS = 1;
static const uint STENCIL_AWAY = 1;
static const uint STENCIL_TOWARDS = 3;
static const uint STENCIL_SIDE = 2 * STENCIL_ACROSS + 1;
static const uint STENCIL_POINTS = STENCIL_SIDE * STENCIL_SIDE * (STENCIL_AWAY + 1 + STENCIL_TOWARDS);
static const uint STENCIL_LEVELS = DENSITY_LOD_LAST - DENSITY_LOD_FIRST + 1;
static const uint STENCIL_WIDTH = 32;
// A block's first layer's inputs, the sum so far and the level's reads.
static const uint STENCIL_INPUTS = STENCIL_WIDTH + 2 * STENCIL_POINTS;
static const uint STENCIL_ENTER_VECTORS = (STENCIL_INPUTS * STENCIL_WIDTH + STENCIL_WIDTH) / 4;
static const uint STENCIL_LAYER_VECTORS = (STENCIL_WIDTH * STENCIL_WIDTH + STENCIL_WIDTH) / 4;
static const uint STENCIL_HEAD = STENCIL_LEVELS * (STENCIL_ENTER_VECTORS + STENCIL_LAYER_VECTORS);
static const uint STENCIL_OUT = STENCIL_HEAD + STENCIL_LAYER_VECTORS;
public static const uint STENCIL_NETWORK_VECTORS = STENCIL_OUT + (4 * STENCIL_WIDTH + 4) / 4;

// The network that takes the sky's light: as the sun's, on the same grid, so that with
// it it adds no reads of its own, but reading only the density, and out of its head, in
// the stencil's frame and to order 2: per spherical harmonic j of the sky's radiance,
// the fluence (output j) and the flux in the frame (outputs SH2_COUNT + 3 j on) of its
// light past the first scatter, and the harmonics of the transmittance towards every
// direction (outputs SKY_TRANSMITTANCE + j), through which the sky's light enters
// before it scatters. The light under a sky is the dot of its harmonics with the
// former, and of the transmittance's with the sky's and with its light's flux, so that
// it is linear in the sky as the light is, which python/clouds/sun_network (sky.py)
// trains to hold for any sky by turning the stencil every way. Its weights are laid out
// as the sun's network's (src/render/sky_network.zig).
public StructuredBuffer<float4> bench_sky_network;
static const uint SKY_TRANSMITTANCE = 4 * SH2_COUNT;
static const uint SKY_OUTPUTS = SKY_TRANSMITTANCE + SH2_COUNT;
static const uint SKY_INPUTS = STENCIL_WIDTH + STENCIL_POINTS;
static const uint SKY_ENTER_VECTORS = (SKY_INPUTS * STENCIL_WIDTH + STENCIL_WIDTH) / 4;
static const uint SKY_HEAD = STENCIL_LEVELS * (SKY_ENTER_VECTORS + STENCIL_LAYER_VECTORS);
static const uint SKY_OUT = SKY_HEAD + STENCIL_LAYER_VECTORS;
// Its biases padded to a whole vector.
public static const uint SKY_NETWORK_VECTORS = SKY_OUT + (SKY_OUTPUTS * STENCIL_WIDTH + SKY_OUTPUTS + 3) / 4;

// The grid's point `node`, in cells along the frame's axes: x
// fastest, then y, then z from away from the sun to towards it.
float3 grid_offset(uint node)
{
    return float3(float(node % STENCIL_SIDE), float(node / STENCIL_SIDE % STENCIL_SIDE), float(node / (STENCIL_SIDE * STENCIL_SIDE)))
           - float3(STENCIL_ACROSS, STENCIL_ACROSS, STENCIL_AWAY);
}

// A block's first layer, from its biases and the sum so far, its
// column for input i at `enter` + i STENCIL_WIDTH / 4, `inputs` columns in all.
void stencil_block_start(StructuredBuffer<float4> weights, uint enter, uint inputs, float state[STENCIL_WIDTH], out float4 sums[STENCIL_WIDTH / 4])
{
    [unroll]
    for (uint q = 0; q < STENCIL_WIDTH / 4; q++)
        sums[q] = weights[enter + inputs * STENCIL_WIDTH / 4 + q];
    [unroll]
    for (uint i = 0; i < STENCIL_WIDTH; i++)
    {
        [unroll]
        for (uint q = 0; q < STENCIL_WIDTH / 4; q++)
            sums[q] += state[i] * weights[enter + i * STENCIL_WIDTH / 4 + q];
    }
}

// The block's second layer, at `leave`, added to the sum so far.
void stencil_block_finish(StructuredBuffer<float4> weights, uint leave, float4 sums[STENCIL_WIDTH / 4], inout float state[STENCIL_WIDTH])
{
    float hidden[STENCIL_WIDTH];
    [unroll]
    for (uint j = 0; j < STENCIL_WIDTH; j++)
        hidden[j] = silu(sums[j / 4][j % 4]);
    [unroll]
    for (uint j = 0; j < STENCIL_WIDTH; j++)
        state[j] += network_output(weights, leave, STENCIL_WIDTH, j, hidden);
}

// Per colour channel, the projections onto the harmonics of the sun's frame that
// `bench_sun` holds from texel `first` on, turned onto those of the stencil's frame,
// turned about the sun by `angle` as the stencil's x is. Turning the frame by an angle
// about its z turns (x + i y)^m by -m times it, which mixes each pair of harmonics of
// order m and -m alone.
float3[SH2_COUNT] stencil_frame_harmonics(uint first, float angle)
{
    float3 sky[SH2_COUNT];
    for (uint j = 0; j < SH2_COUNT; j++)
        sky[j] = bench_sun.Load(int3(first + j, 0, 0)).rgb;
    for (uint m = 1; m <= 2; m++)
    {
        float c = cos(float(m) * angle);
        float s = sin(float(m) * angle);
        for (uint l = m; l <= 2; l++)
        {
            float3 real = sky[l * (l + 1) + m];
            float3 imaginary = sky[l * (l + 1) - m];
            sky[l * (l + 1) + m] = c * real + s * imaginary;
            sky[l * (l + 1) - m] = c * imaginary - s * real;
        }
    }
    return sky;
}

// The networks' light at `pos` through the first `count` volumes, x the fluence and yzw
// the flux per colour channel: the sun's past its first scatter and the sky's from
// entry on, each unless it is off, both in the stencil's frame, turned about the sun by
// `turn` of a full turn.
public void mrpnn_light(float3 pos, float turn, uint count, out float4 light[3])
{
    for (uint c = 0; c < 3; c++)
        light[c] = 0.0;
    bool sun_shines = (bench.options.z & CLOUD_BENCH_SUN) != 0;
    bool sky_shines = (bench.options.z & CLOUD_BENCH_SKY) != 0;
    if (!sun_shines && !sky_shines)
        return;
    float voxel = finest_voxel(count);
    float3 sun = bench_sun_direction();
    float3 across;
    float3 across2;
    sun_frame(sun, across, across2);
    float angle = 2.0 * PI * turn;
    float3 x = cos(angle) * across + sin(angle) * across2;
    float3 y = cross(sun, x);
    // A lone volume's frame, taken once rather than at every read.
    BenchVolume lone = BenchVolume(0);
    float sun_state[STENCIL_WIDTH];
    float sky_state[STENCIL_WIDTH];
    [unroll]
    for (uint j = 0; j < STENCIL_WIDTH; j++)
    {
        sun_state[j] = 0.0;
        sky_state[j] = 0.0;
    }
    for (uint k = 0; k < STENCIL_LEVELS; k++)
    {
        uint level = DENSITY_LOD_FIRST + k;
        float cell = voxel * float(1u << level);
        uint sun_enter = k * (STENCIL_ENTER_VECTORS + STENCIL_LAYER_VECTORS);
        uint sky_enter = k * (SKY_ENTER_VECTORS + STENCIL_LAYER_VECTORS);
        // The blocks' first layers column by column, each of their inputs, the sum so
        // far and then the reads, added in as it comes rather than held.
        float4 sun_sums[STENCIL_WIDTH / 4];
        float4 sky_sums[STENCIL_WIDTH / 4];
        if (sun_shines)
            stencil_block_start(bench_stencil_network, sun_enter, STENCIL_INPUTS, sun_state, sun_sums);
        if (sky_shines)
            stencil_block_start(bench_sky_network, sky_enter, SKY_INPUTS, sky_state, sky_sums);
        for (uint node = 0; node < STENCIL_POINTS; node++)
        {
            float3 offset = grid_offset(node);
            float2 read = stencil_read(pos + cell * (offset.x * x + offset.y * y + offset.z * sun), level, count, lone);
            float density = log(1.0 + read.x * cell);
            if (sun_shines)
            {
                float sun_depth = log(1.0 + read.y);
                uint column = sun_enter + (STENCIL_WIDTH + 2 * node) * STENCIL_WIDTH / 4;
                [unroll]
                for (uint q = 0; q < STENCIL_WIDTH / 4; q++)
                    sun_sums[q] += density * bench_stencil_network[column + q] + sun_depth * bench_stencil_network[column + STENCIL_WIDTH / 4 + q];
            }
            if (sky_shines)
            {
                uint column = sky_enter + (STENCIL_WIDTH + node) * STENCIL_WIDTH / 4;
                [unroll]
                for (uint q = 0; q < STENCIL_WIDTH / 4; q++)
                    sky_sums[q] += density * bench_sky_network[column + q];
            }
        }
        if (sun_shines)
            stencil_block_finish(bench_stencil_network, sun_enter + STENCIL_ENTER_VECTORS, sun_sums, sun_state);
        if (sky_shines)
            stencil_block_finish(bench_sky_network, sky_enter + SKY_ENTER_VECTORS, sky_sums, sky_state);
    }
    if (sun_shines)
    {
        float head[STENCIL_WIDTH];
        [unroll]
        for (uint j = 0; j < STENCIL_WIDTH; j++)
            head[j] = silu(network_output(bench_stencil_network, STENCIL_HEAD, STENCIL_WIDTH, j, sun_state));
        float out[4];
        [unroll]
        for (uint j = 0; j < 4; j++)
            out[j] = network_output(bench_stencil_network, STENCIL_OUT, 4, j, head);
        float3 v = out[1] * x + out[2] * y + out[3] * sun;
        float4 sunlight = exp2(out[0]) * float4(1.0, v / (1.0 + length(v)));
        float3 irradiance = bench_sun.Load(int3(0, 0, 0)).rgb;
        for (uint c = 0; c < 3; c++)
            light[c] += irradiance[c] * sunlight;
    }
    if (sky_shines)
    {
        float head[STENCIL_WIDTH];
        [unroll]
        for (uint j = 0; j < STENCIL_WIDTH; j++)
            head[j] = silu(network_output(bench_sky_network, SKY_HEAD, STENCIL_WIDTH, j, sky_state));
        float out[SKY_OUTPUTS];
        [unroll]
        for (uint j = 0; j < SKY_OUTPUTS; j++)
            out[j] = network_output(bench_sky_network, SKY_OUT, SKY_OUTPUTS, j, head);
        float3 sky[SH2_COUNT] = stencil_frame_harmonics(BENCH_SUN_FRAME_SKY, angle);
        float3 direct_flux[3][SH2_COUNT];
        for (uint k = 0; k < 3; k++)
            direct_flux[k] = stencil_frame_harmonics(BENCH_SKY_DIRECT_FLUX + k * SH2_COUNT, angle);
        float3 fluence = 0.0;
        // Row c: channel c's flux past the first scatter in the frame, and the light's
        // that enters before it scatters in the bench's.
        float3x3 scattered_flux = 0.0;
        float3x3 entering_flux = 0.0;
        for (uint j = 0; j < SH2_COUNT; j++)
        {
            float transmittance = out[SKY_TRANSMITTANCE + j];
            fluence += sky[j] * (out[j] + transmittance);
            float3 v = float3(out[SH2_COUNT + 3 * j], out[SH2_COUNT + 3 * j + 1], out[SH2_COUNT + 3 * j + 2]);
            scattered_flux += float3x3(sky[j].r * v, sky[j].g * v, sky[j].b * v);
            entering_flux += transpose(float3x3(direct_flux[0][j], direct_flux[1][j], direct_flux[2][j])) * transmittance;
        }
        for (uint c = 0; c < 3; c++)
            light[c] += float4(fluence[c], scattered_flux[c].x * x + scattered_flux[c].y * y + scattered_flux[c].z * sun + entering_flux[c]);
    }
}
