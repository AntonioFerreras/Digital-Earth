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
// onto spherical harmonic j, for the approximation's sky light.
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
        SpectralMediumBundle media = SpectralMediumBundle(ozone_cross_section, ozone_profile, bundle.wavelength, scene.media);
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
    march.march(span.x, span.y, span.y, unused);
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
