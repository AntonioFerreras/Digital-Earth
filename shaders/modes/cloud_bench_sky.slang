// The cloud bench's light for the sun of `frame`, linear Rec.709: the air in the
// channels (clouds/air.slang), made of the spectral atmosphere; the sky's
// radiance by direction from the clouds' centre, marched through that air without the
// clouds, for the lighting; and the sun's irradiance through the air at the clouds'
// centre. Below the horizon the march ends at a black planet.

import atmosphere.media;
import atmosphere.scattering_luts;
import clouds.air;
import clouds.bench_frame;
import common.constants;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;
import spectral.cie;
import spectral.planck;

// The ray marcher's multiple-scattering table, as atmosphere/scattering_luts.slang
// lays it out.
Texture3D<float4> multiple_scattering_lut;
[format("rgba32f")]
RWTexture2D<float4> bench_air_target;
[format("rgba16f")]
RWTexture2D<float4> bench_sky_target;
// Texel (0, 0): the sun's irradiance; texels (1 + j, 0): the sky's radiance projected
// onto spherical harmonic j, for the approximation's sky light; texels
// (1 + SH3_COUNT + k, 0): the radiance of the sky's node k (`bake_sky_nodes`).
[format("rgba32f")]
RWTexture2D<float4> bench_sun_target;

static const uint SKY_PROJECTION_DIRECTION_COUNT = 4096;

// The colour of `spectrum` lit by the sun, XYZ, summed over the bundles of the
// multiple-scattering table's slices, which stratify the CIE sampling from end to end.
interface ISunlitSpectrum
{
    Spectrum at(WavelengthBundle bundle, uint slice);
}

float3 sunlit_xyz<S : ISunlitSpectrum>(S spectrum)
{
    float3 xyz = 0.0;
    for (uint slice = 0; slice < MULTIPLE_SCATTERING_LUT_SIZE.z; slice++)
    {
        WavelengthBundle bundle = sample_wavelength_bundle(cie, multiple_scattering_slice_u(slice));
        Spectrum value = spectrum.at(bundle, slice);
        for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
            value[k] *= solar_irradiance(bundle.wavelength[k]);
        xyz += mul(bundle.xyz_weight, value);
    }
    return xyz / float(MULTIPLE_SCATTERING_LUT_SIZE.z);
}

// The sun's own light.
struct Sunlight : ISunlitSpectrum
{
    Spectrum at(WavelengthBundle bundle, uint slice)
    {
        return Spectrum(1.0);
    }
};

// One medium's extinction at unit density: Rayleigh, Mie or ozone.
struct Extinction : ISunlitSpectrum
{
    uint medium;

    Spectrum at(WavelengthBundle bundle, uint slice)
    {
        SpectralMediumBundle media = SpectralMediumBundle(ozone_cross_section, ozone_profile, bundle.wavelength, scene.media, asfloat(scene.config.w));
        Spectrum value;
        for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
            value[k] = media.extinction[k][medium];
        return value;
    }
};

// The multiple-scattering table's light at one of its texels.
struct Gathered : ISunlitSpectrum
{
    uint2 texel;

    Spectrum at(WavelengthBundle bundle, uint slice)
    {
        return multiple_scattering_lut.Load(int4(texel, slice, 0));
    }
};

// A thread to a texel of `bench_air`: each channel's value is the sunlit colour of
// what it holds over that of the sun's light alone.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void bake_air(uint3 thread: SV_DispatchThreadID)
{
    if (any(thread.xy >= BENCH_AIR_SIZE))
        return;
    float3 sunlight = xyz_to_rec709(sunlit_xyz(Sunlight()));
    float3 value = sunlight;
    if (thread.y < AIR_COEFFICIENTS_ROW)
        value = xyz_to_rec709(sunlit_xyz(Gathered(thread.xy))) / sunlight;
    else if (thread.x > AIR_SUN && thread.x <= AIR_OZONE)
        value = xyz_to_rec709(sunlit_xyz(Extinction(thread.x - AIR_RAYLEIGH))) / sunlight;
    else if (thread.x > AIR_OZONE)
        value = 0.0;
    bench_air_target[thread.xy] = float4(value, 0.0);
}

// The sky's radiance along `dir` from `pos`, planet-centred metres, without the clouds.
float3 sky_radiance(float3 pos, float3 dir)
{
    float2 span = air_span(pos, dir);
    AirMarch march = AirMarch(pos, dir, 0.5, false);
    AirMarch unused;
    march.march(span.x, span.y, span.y, unused, air_hits_ground(pos, dir));
    return march.light();
}

[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void bake_sky(uint3 thread: SV_DispatchThreadID)
{
    if (any(thread.xy >= BENCH_SKY_SIZE))
        return;
    float3 dir = sky_direction((float2(thread.xy) + 0.5) / float2(BENCH_SKY_SIZE));
    bench_sky_target[thread.xy] = float4(sky_radiance(bench.centre.xyz, dir), 0.0);
}

// The threads that share the projection's directions out, each taking every
// PROJECTION_THREADS-th: one thread looping over them all is slow however idle the GPU.
static const uint PROJECTION_THREADS = 64;
// Per thread and harmonic, the sky's radiance times the harmonic, summed over the
// thread's directions.
static groupshared float3 projection_sums[PROJECTION_THREADS * SH3_COUNT];

// One group, after `bake_sky`.
[shader("compute")]
[numthreads(PROJECTION_THREADS, 1, 1)]
void bake_sun(uint thread: SV_GroupIndex)
{
    // A Fibonacci sphere of directions, each reading its nearest texel.
    float3 sky[SH3_COUNT];
    for (uint j = 0; j < SH3_COUNT; j++)
        sky[j] = 0.0;
    for (uint i = thread; i < SKY_PROJECTION_DIRECTION_COUNT; i += PROJECTION_THREADS)
    {
        float z = 1.0 - (2.0 * float(i) + 1.0) / float(SKY_PROJECTION_DIRECTION_COUNT);
        float phi = float(i) * PI * (3.0 - sqrt(5.0));
        float ring = sqrt(1.0 - z * z);
        float3 dir = float3(ring * cos(phi), z, ring * sin(phi));
        uint2 texel = min(uint2(sky_uv(dir) * float2(BENCH_SKY_SIZE)), BENCH_SKY_SIZE - 1);
        float3 radiance = bench_sky_target[texel].rgb;
        float basis[SH3_COUNT] = sh_basis<3>(dir);
        for (uint j = 0; j < SH3_COUNT; j++)
            sky[j] += radiance * basis[j];
    }
    for (uint j = 0; j < SH3_COUNT; j++)
        projection_sums[SH3_COUNT * thread + j] = sky[j];
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        Air air = Air();
        bench_sun_target[uint2(0, 0)] = float4(air.sun * air.transmittance(ColumnDensity(column_density_lut, bench.centre.xyz, frame.sun_direction.xyz)), 0.0);
    }
    // A harmonic's sum is then a thread's.
    if (thread >= SH3_COUNT)
        return;
    float3 summed = 0.0;
    for (uint other = 0; other < PROJECTION_THREADS; other++)
        summed += projection_sums[SH3_COUNT * other + thread];
    bench_sun_target[uint2(1 + thread, 0)] = float4(4.0 * PI / float(SKY_PROJECTION_DIRECTION_COUNT) * summed, 0.0);
}

// Per node, the sky's radiance times the node's weight over the sphere, and the
// node's overlaps with every other: the least-squares system the solve reduces.
static groupshared float3 node_sums[SKY_NODES];
static groupshared float node_overlaps[SKY_NODES * SKY_NODES];
// The threads that share a node's row out, each taking every SKY_FIT_LANES-th texel:
// one to a node walks the table for a tenth of a second.
static const uint SKY_FIT_LANES = 1024 / SKY_NODES;

// One group, after `bake_sky`: the nodes' radiances whose weighed sum is closest to the
// sky's table over the sphere, least squares. Threads by node and then lane: each sums
// its node's row over its texels, and the lanes add theirs in turn, so that no two
// threads write one sum at once.
[shader("compute")]
[numthreads(SKY_NODES * SKY_FIT_LANES, 1, 1)]
void bake_sky_nodes(uint thread: SV_GroupIndex)
{
    uint node = thread % SKY_NODES;
    uint lane = thread / SKY_NODES;
    float row[SKY_NODES];
    for (uint k = 0; k < SKY_NODES; k++)
        row[k] = 0.0;
    float3 sum = 0.0;
    for (uint texel = lane; texel < BENCH_SKY_SIZE.x * BENCH_SKY_SIZE.y; texel += SKY_FIT_LANES)
    {
        uint2 at = uint2(texel % BENCH_SKY_SIZE.x, texel / BENCH_SKY_SIZE.x);
        float2 uv = (float2(at) + 0.5) / float2(BENCH_SKY_SIZE);
        float3 dir = sky_direction(uv);
        SkyNodeWeights weights = sky_node_weights(dir, frame.sun_direction.xyz);
        float own = 0.0;
        for (uint entry = 0; entry < SKY_NODE_REACH; entry++)
            own += weights.nodes[entry] == node ? weights.weights[entry] : 0.0;
        if (own == 0.0)
            continue;
        // The texel's solid angle: cos(elevation) d(elevation) d(azimuth), its elevation
        // the square of 2 v - 1 times a quarter turn.
        float solid = sqrt(saturate(1.0 - dir.y * dir.y)) * 2.0 * PI * abs(2.0 * uv.y - 1.0) / float(BENCH_SKY_SIZE.y) * 2.0 * PI / float(BENCH_SKY_SIZE.x);
        sum += solid * own * bench_sky_target[at].rgb;
        for (uint entry = 0; entry < SKY_NODE_REACH; entry++)
            row[weights.nodes[entry]] += solid * own * weights.weights[entry];
    }
    if (thread < SKY_NODES)
    {
        node_sums[node] = 0.0;
        for (uint k = 0; k < SKY_NODES; k++)
            node_overlaps[SKY_NODES * node + k] = 0.0;
    }
    for (uint turn = 0; turn < SKY_FIT_LANES; turn++)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane == turn)
        {
            node_sums[node] += sum;
            for (uint k = 0; k < SKY_NODES; k++)
                node_overlaps[SKY_NODES * node + k] += row[k];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0)
        return;
    // The overlaps are symmetric and positive definite: elimination needs no pivots.
    for (uint column = 0; column < SKY_NODES; column++)
    {
        for (uint r = column + 1; r < SKY_NODES; r++)
        {
            float factor = node_overlaps[SKY_NODES * r + column] / node_overlaps[SKY_NODES * column + column];
            for (uint c = column; c < SKY_NODES; c++)
                node_overlaps[SKY_NODES * r + c] -= factor * node_overlaps[SKY_NODES * column + c];
            node_sums[r] -= factor * node_sums[column];
        }
    }
    for (uint back = 0; back < SKY_NODES; back++)
    {
        uint r = SKY_NODES - 1 - back;
        float3 value = node_sums[r];
        for (uint c = r + 1; c < SKY_NODES; c++)
            value -= node_overlaps[SKY_NODES * r + c] * node_sums[c];
        node_sums[r] = value / node_overlaps[SKY_NODES * r + r];
        bench_sun_target[uint2(1 + SH3_COUNT + r, 0)] = float4(node_sums[r], 0.0);
    }
}
