// The cloud bench's light for the sun of `frame`: the sky's radiance by direction
// from the clouds' centre, marched through the atmosphere by the ray marcher's
// segment march (earth/segment_march.slang) as Hillaire's sky-view table, for the
// lighting; the sky through the camera's pixels from the camera, for the background;
// and the sun's irradiance through the atmosphere at the clouds' centre. Below the
// horizon the march ends at a black planet. All are linear Rec.709, averaged over
// wavelength bundles that stratify the CIE sampling.

import atmosphere.media;
import atmosphere.phase;
import atmosphere.scattering_luts;
import atmosphere.sunlight;
import clouds.bench_frame;
import common.constants;
import common.geometry;
import common.spherical_harmonics;
import earth.cloud_shadow;
import earth.cloud_shell;
import earth.segment_march;
import shared.bindings;
import shared.uniforms;
import spectral.cie;
import spectral.planck;

[format("rgba16f")]
RWTexture2D<float4> bench_sky_target;
// The sky through the camera, a texel per SKY_VIEW_STRIDE pixels of the frame.
[format("rgba16f")]
RWTexture2D<float4> bench_sky_view_target;
// Texel (0, 0): the sun's irradiance; texels (1 + j, 0): the sky's radiance projected
// onto spherical harmonic j, for the approximation's sky light.
[format("rgba32f")]
RWTexture2D<float4> bench_sun_target;

static const uint SKY_BUNDLE_COUNT = 16;
static const uint SKY_PROJECTION_DIRECTION_COUNT = 4096;
static const uint SKY_VIEW_STRIDE = 4;

// The sky's radiance along `dir` from `pos`.
float3 sky_radiance(float3 pos, float3 dir)
{
    float3 sun = frame.sun_direction.xyz;
    CloudMedium clouds = CloudMedium(scene);
    clouds.enabled = false;
    SunFrame sun_frame = SunFrame(sun);
    float2 atmosphere = ray_sphere(pos, dir, ATMOSPHERE_RADIUS);
    float2 planet = ray_sphere(pos, dir, PLANET_RADIUS);
    float t_end = planet.x > 0.0 ? planet.x : atmosphere.y;
    float3 rgb = 0.0;
    for (uint k = 0; k < SKY_BUNDLE_COUNT; k++)
    {
        WavelengthBundle w = sample_wavelength_bundle(cie, (float(k) + 0.5) / float(SKY_BUNDLE_COUNT));
        SpectralMediumBundle media = SpectralMediumBundle(ozone_cross_section, ozone_profile, w.wavelength, scene.media);
        // The sky is the light source, so it keeps its own multiple scattering under
        // SCENE_SINGLE_SCATTERING.
        SegmentMarch march = SegmentMarch(media, clouds, sun_frame, w.u, pos, dir, sun, float3(0.5), false, true, true);
        march.march(max(atmosphere.x, 0.0), t_end);
        Spectrum radiance = march.segment.in_scattering;
        for (int j = 0; j < BUNDLE_WAVELENGTH_COUNT; j++)
            radiance[j] *= solar_irradiance(w.wavelength[j]);
        rgb += xyz_to_rec709(mul(w.xyz_weight, radiance));
    }
    return rgb / float(SKY_BUNDLE_COUNT);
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

// Texel centres at the frame's points the background's bilinear read maps them to, so
// that the read interpolates the sky exactly between them.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void bake_sky_view(uint3 thread: SV_DispatchThreadID)
{
    uint2 size;
    bench_sky_view_target.GetDimensions(size.x, size.y);
    if (any(thread.xy >= size))
        return;
    float2 point = (float2(thread.xy) + 0.5) * float2(frame.frame.yz) / float2(size);
    bench_sky_view_target[thread.xy] = float4(sky_radiance(frame.camera_position.xyz, camera_direction(point)), 0.0);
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
        bench_sun_target[uint2(0, 0)] = float4(sun_irradiance(bench.centre.xyz, frame.sun_direction.xyz), 0.0);
    // A harmonic's sum is then a thread's.
    if (thread >= SH3_COUNT)
        return;
    float3 summed = 0.0;
    for (uint other = 0; other < PROJECTION_THREADS; other++)
        summed += projection_sums[SH3_COUNT * other + thread];
    bench_sun_target[uint2(1 + thread, 0)] = float4(4.0 * PI / float(SKY_PROJECTION_DIRECTION_COUNT) * summed, 0.0);
}
