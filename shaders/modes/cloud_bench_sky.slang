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
import clouds.bench_volume;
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
// onto spherical harmonic j, for the approximation's sky light; texels
// (BENCH_SUN_FRAME_SKY + j, 0), to order 2, onto those of the sun's frame
// (clouds/bench_volume.slang's `sun_frame`, the sun as z); and texels
// (BENCH_SKY_DIRECT_FLUX + 9 k + j, 0), the flux along axis k of the sky's light
// weighed by harmonic j of the sun's frame, -integral L Y_j omega_k, so that the flux of
// the sky's light through a transmittance of harmonics t_j is their dot with t. The
// MRPNN light's sky network turns both about the sun as its stencil turns.
[format("rgba32f")]
RWTexture2D<float4> bench_sun_target;
// Slice n: `bench_sky_target` after n scatters by the droplets' phase, the light from
// each direction spread about it, in the same mapping.
[format("rgba16f")]
RWTexture3D<float4> bench_sky_scatters_target;

static const uint SKY_BUNDLE_COUNT = 16;
static const uint SKY_PROJECTION_DIRECTION_COUNT = 4096;
static const uint SKY_VIEW_STRIDE = 4;
// Of a scatter's spread about a direction, per lobe of the phase: strata of its
// cosine, and directions about the axis.
static const uint SKY_SCATTER_COSINES = 32;
static const uint SKY_SCATTER_AZIMUTHS = 8;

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
    bench_sky_target[thread.xy] = float4(sky_radiance(bench.centre.xyz, world_direction(dir)), 0.0);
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

// One thread, after `bake_sky`.
[shader("compute")]
[numthreads(1, 1, 1)]
void bake_sun(uint3 thread: SV_DispatchThreadID)
{
    bench_sun_target[uint2(0, 0)] = float4(sun_irradiance(bench.centre.xyz, frame.sun_direction.xyz), 0.0);

    float3 sun = bench_sun_direction();
    float3 across;
    float3 across2;
    sun_frame(sun, across, across2);
    // A Fibonacci sphere of directions, each reading its nearest texel.
    float3 sky[SH3_COUNT];
    for (uint j = 0; j < SH3_COUNT; j++)
        sky[j] = 0.0;
    float3 sun_frame_sky[SH2_COUNT];
    float3 direct_flux[3][SH2_COUNT];
    for (uint j = 0; j < SH2_COUNT; j++)
    {
        sun_frame_sky[j] = 0.0;
        for (uint k = 0; k < 3; k++)
            direct_flux[k][j] = 0.0;
    }
    for (uint i = 0; i < SKY_PROJECTION_DIRECTION_COUNT; i++)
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
        float sun_frame_basis[SH2_COUNT] = sh_basis<2>(float3(dot(dir, across), dot(dir, across2), dot(dir, sun)));
        for (uint j = 0; j < SH2_COUNT; j++)
        {
            sun_frame_sky[j] += radiance * sun_frame_basis[j];
            // The light from `dir` travels against it.
            for (uint k = 0; k < 3; k++)
                direct_flux[k][j] -= radiance * sun_frame_basis[j] * dir[k];
        }
    }
    float weight = 4.0 * PI / float(SKY_PROJECTION_DIRECTION_COUNT);
    for (uint j = 0; j < SH3_COUNT; j++)
        bench_sun_target[uint2(1 + j, 0)] = float4(weight * sky[j], 0.0);
    for (uint j = 0; j < SH2_COUNT; j++)
    {
        bench_sun_target[uint2(BENCH_SUN_FRAME_SKY + j, 0)] = float4(weight * sun_frame_sky[j], 0.0);
        for (uint k = 0; k < 3; k++)
            bench_sun_target[uint2(BENCH_SKY_DIRECT_FLUX + k * SH2_COUNT + j, 0)] = float4(weight * direct_flux[k][j], 0.0);
    }
}

// Slice `bench.volume_count.y`, after `bake_sky` and the slice before it: the sky's
// own, or the slice before scattered once more, by the phase's whole peak the first
// time as the reference's first bounce is. Each lobe is spread by itself: over its
// cosine's strata, and about the axis over evenly spaced directions, turned from one
// stratum to the next by the golden ratio, so that the spread favours no direction
// across the axis.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void bake_sky_scatters(uint3 thread: SV_DispatchThreadID)
{
    if (any(thread.xy >= BENCH_SKY_SIZE))
        return;
    uint scatter = bench.volume_count.y;
    if (scatter == 0)
    {
        bench_sky_scatters_target[uint3(thread.xy, 0)] = bench_sky_target[thread.xy];
        return;
    }
    float3 dir = sky_direction((float2(thread.xy) + 0.5) / float2(BENCH_SKY_SIZE));
    bool reduce_peak = scatter > 1;
    float peak = cloud_phase_peak(reduce_peak);
    float3 radiance = 0.0;
    for (uint lobe = 0; lobe < 2; lobe++)
    {
        float3 spread = 0.0;
        for (uint k = 0; k < SKY_SCATTER_COSINES; k++)
        {
            float turn = frac(float(k) * 0.5 * (sqrt(5.0) - 1.0));
            for (uint a = 0; a < SKY_SCATTER_AZIMUTHS; a++)
            {
                // `sample_cloud_phase` takes Draine's lobe below its share and the peak's above.
                float3 u = float3(float(lobe), (float(k) + 0.5) / float(SKY_SCATTER_COSINES), (float(a) + turn) / float(SKY_SCATTER_AZIMUTHS));
                float3 from = sample_cloud_phase(u, dir, reduce_peak);
                uint2 texel = min(uint2(sky_uv(from) * float2(BENCH_SKY_SIZE)), BENCH_SKY_SIZE - 1);
                spread += bench_sky_scatters_target[uint3(texel, scatter - 1)].rgb;
            }
        }
        radiance += (lobe == 0 ? 1.0 - peak : peak) * spread;
    }
    bench_sky_scatters_target[uint3(thread.xy, scatter)] = float4(radiance / float(SKY_SCATTER_COSINES * SKY_SCATTER_AZIMUTHS), 0.0);
}
