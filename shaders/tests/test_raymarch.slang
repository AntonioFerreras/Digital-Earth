// The ray marcher's baked LUTs against direct evaluations, through the
// golden-test I/O of harness.slang (src/render/test_raymarch.zig drives it).

import atmosphere.bruneton;
import atmosphere.media;
import atmosphere.scattering_luts;
import atmosphere.solar_disk;
import common.constants;
import shared.uniforms;
import spectral.cie;
import tests.harness;

ConstantBuffer<SceneUniforms> scene;
StructuredBuffer<float> ozone_cross_section;
StructuredBuffer<float> ozone_profile;
SamplerState linear_clamp;
Texture2D<float4> column_density_lut;
Texture3D<float4> multiple_scattering_lut;
StructuredBuffer<float> cie;

static const uint REFERENCE_STEP_COUNT = 1 << 16;

// Input (mu, altitude, wavelength); output (LUT lookup, reference). The
// reference is a fine midpoint integral with compensated summation, 0 for
// rays that hit the planet.
[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void transmittance_reference(uint3 thread: SV_DispatchThreadID)
{
    Case c = Case(thread.x, 3, 2);
    if (!c.valid)
        return;
    float3 input = c.load<3>(0);
    float mu = input.x;
    float r = PLANET_RADIUS + input.y;
    SpectralMedium medium = SpectralMedium(ozone_cross_section, ozone_profile, input.z, scene.media);
    float3 position = float3(0.0, r, 0.0);
    float3 dir = float3(sqrt(1.0 - mu * mu), mu, 0.0);
    float lookup = ColumnDensity(column_density_lut, position, dir).transmittance(medium.extinction);

    float reference = 0.0;
    if (!ray_intersects_ground(r, mu))
    {
        float dt = distance_to_atmosphere_top(r, mu) / float(REFERENCE_STEP_COUNT);
        float3 sum = 0.0;
        float3 compensation = 0.0;
        for (uint i = 0; i < REFERENCE_STEP_COUNT; i++)
        {
            float3 term = medium.density(position + (float(i) + 0.5) * dt * dir) - compensation;
            float3 next = sum + term;
            compensation = (next - sum) - term;
            sum = next;
        }
        reference = exp(-dot(medium.extinction, sum * dt));
    }
    c.store<2>(0, float2(lookup, reference));
}

// Input (u, v, bundle u, member) at multiple-scattering texel centres; output (LUT
// lookup at the decoded point for that member, its direct radiance, second order, f_ms).
[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void multiple_scattering_reference(uint3 thread: SV_DispatchThreadID)
{
    Case c = Case(thread.x, 4, 4);
    if (!c.valid)
        return;
    float4 input = c.load<4>(0);
    uint member = uint(input.w);
    float2 mu_s_h = multiple_scattering_mu_s_h(input.xy);
    float wavelength = sample_wavelength_bundle(cie, input.z).wavelength[member];
    SpectralMedium medium = SpectralMedium(ozone_cross_section, ozone_profile, wavelength, scene.media);
    float3 position = float3(0.0, PLANET_RADIUS + mu_s_h.y, 0.0);
    float3 sun = float3(sqrt(1.0 - mu_s_h.x * mu_s_h.x), mu_s_h.x, 0.0);
    float4 bundle_lookup = MultipleScatteringLookup(position, sun).sample(multiple_scattering_lut, linear_clamp, input.z);
    float lookup = bundle_lookup[member];
    MultipleScattering direct = multiple_scattering(column_density_lut, medium, mu_s_h.x, mu_s_h.y);
    c.store<4>(0, float4(lookup, direct.radiance(), direct.second_order, direct.transfer));
}

// Check the clipped quadrature against a much finer full-disk sweep.
// Inputs are altitude, centre elevation above the limb in solar radii,
// and wavelength. Include the zero-transmission strips behind Earth.
[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void solar_disk_reference(uint3 thread: SV_DispatchThreadID)
{
    Case c = Case(thread.x, 3, 3);
    if (!c.valid) return;
    float3 input = c.load<3>(0);
    float r = PLANET_RADIUS + input.x;
    float dip = horizon_dip(r);
    float mu = sin(input.y * SUN_ANGULAR_RADIUS - asin(dip));
    SolarDisk disk = SolarDisk(mu, dip);
    SpectralMedium medium = SpectralMedium(ozone_cross_section, ozone_profile, input.z, scene.media);
    float3 pos = float3(0.0, r, 0.0);
    float2 sum = 0.0;
    for (uint i = 0; i < SOLAR_STRIPS; ++i)
    {
        float w;
        float y = disk.strip(i, w);
        float3 dir = float3(sqrt(1.0 - y * y), y, 0.0);
        ColumnDensity col = ColumnDensity(column_density_lut, pos, dir);
        sum += w * float2(exp(-dot(medium.extinction, col.density)), 1.0);
    }
    float2 reference = 0.0;
    for (uint j = 0; j < 1024; ++j)
    {
        float u = (float(j) + 0.5) / 512.0 - 1.0;
        float angle = (input.y + u) * SUN_ANGULAR_RADIUS - asin(dip);
        float3 dir = float3(cos(angle), sin(angle), 0.0);
        ColumnDensity col = ColumnDensity(column_density_lut, pos, dir);
        reference += sqrt(1.0 - u * u) * float2(col.transmittance(medium.extinction), 1.0);
    }
    c.store<3>(0, float3(disk.visible_area, disk.visible_area * sum.x / max(sum.y, 1e-8), reference.x / reference.y));
}
