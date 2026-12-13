// The cloud bench's air in linear Rec.709, which modes/cloud_bench_sky.slang's
// `bake_air` makes of the spectral atmosphere: the sun's irradiance above it, the
// media's extinction at unit density per channel, and the multiple-scattering table
// per channel. A channel's coefficient is the one that gives thin air its colour, the
// spectral coefficient averaged over the sun's light as the channel sees it. The air's
// march around the clouds (`AirMarch`) reads it, and the clouds' shadows on the air
// (clouds/brick_map.slang's `sun_shadow`).

module air;

import atmosphere.media;
import atmosphere.phase;
import atmosphere.scattering_luts;
import atmosphere.step_placement;
import clouds.bench_frame;
import clouds.brick_map;
import common.constants;
import common.geometry;
import shared.bindings;
import shared.uniforms;

// Rows below AIR_COEFFICIENTS_ROW: the multiple-scattering table, at the spectral
// table's (u, v), per unit of the sun's irradiance in each channel. That row: at x
// AIR_SUN the sun's irradiance above the air, then the Rayleigh, Mie and ozone
// extinction at unit density.
public Texture2D<float4> bench_air;
public static const uint AIR_COEFFICIENTS_ROW = MULTIPLE_SCATTERING_LUT_SIZE.y;
public static const uint2 BENCH_AIR_SIZE = uint2(MULTIPLE_SCATTERING_LUT_SIZE.x, AIR_COEFFICIENTS_ROW + 1);
public static const uint AIR_SUN = 0;
public static const uint AIR_RAYLEIGH = 1;
public static const uint AIR_MIE = 2;
public static const uint AIR_OZONE = 3;

// The air in the channels, with the scene's media constants.
public struct Air : IAirExtinction
{
    public float3 sun;
    float3 rayleigh;
    float3 mie;
    float3 ozone;
    float turbidity;
    float rayleigh_sea_level_density;

    public __init()
    {
        sun = coefficient(AIR_SUN);
        rayleigh = coefficient(AIR_RAYLEIGH);
        mie = coefficient(AIR_MIE);
        ozone = coefficient(AIR_OZONE);
        turbidity = scene.media.x;
        rayleigh_sea_level_density = scene.media.w;
    }

    static float3 coefficient(uint index)
    {
        return bench_air.Load(int3(index, AIR_COEFFICIENTS_ROW, 0)).rgb;
    }

    // (Rayleigh, Mie, ozone) densities at `position`, planet-centred metres.
    public float3 density(float3 position)
    {
        return media_density(ozone_profile, length(position) - PLANET_RADIUS, turbidity, rayleigh_sea_level_density);
    }

    public float3 extinction_of(float3 density)
    {
        return rayleigh * density.x + mie * density.y + ozone * density.z;
    }

    // Rayleigh's and Mie's scattering at `density`, a row each.
    public float2x3 scattering_of(float3 density)
    {
        return float2x3(rayleigh * (RAYLEIGH_ALBEDO * density.x), mie * (AEROSOL_ALBEDO * density.y));
    }

    public float extinction(float3 position)
    {
        return dot(extinction_of(density(position)), float3(1.0));
    }

    // Through the air of `column`.
    public float3 transmittance(ColumnDensity column)
    {
        return column.visible ? exp(-extinction_of(column.density)) : float3(0.0);
    }

    // The isotropic radiance of all scattering orders above the first at `position`
    // for the sun towards `sun_direction`, per unit of the sun's irradiance.
    public float3 multiple_scattering(float3 position, float3 sun_direction)
    {
        // Within the table's rows, which end where the coefficients' begin.
        float2 uv = MultipleScatteringLookup(position, sun_direction).uv;
        float v = clamp(uv.y * float(AIR_COEFFICIENTS_ROW), 0.5, float(AIR_COEFFICIENTS_ROW) - 0.5) / float(BENCH_AIR_SIZE.y);
        return bench_air.SampleLevel(linear_clamp, float2(uv.x, v), 0.0).rgb;
    }
};

// The air's light and transmittance along a ray, marched a segment at a time, in
// order: the sun's single scattering, by Rayleigh's and Mie's phases, and the
// multiple-scattering table's light. With `shadows` the clouds' shadows dim the
// first, and the same blurred over the last cascade's lines the second: the air's
// light of many scatterings gathers from as far as the last cascade's lines lie apart
// and farther, so it sees the clouds' cover there and not one cloud's shadow.
public struct AirMarch
{
    Air air;
    float3 origin;
    float3 dir;
    float3 sun;
    float2 phases;
    float jitter;
    bool shadows;
    // Per unit of the sun's irradiance until `light` returns it.
    float3 in_scattered;
    public float3 transmittance;

    // From `origin`, planet-centred metres, along the unit `dir`; `jitter` in [0, 1)
    // places each step's sample within it.
    public __init(float3 origin, float3 dir, float jitter, bool shadows)
    {
        air = Air();
        this.origin = origin;
        this.dir = dir;
        sun = frame.sun_direction.xyz;
        float cos_theta = dot(dir, sun);
        phases = float2(rayleigh_phase(cos_theta), klein_nishina_phase(cos_theta, MIE_KLEIN_NISHINA_E));
        this.jitter = jitter;
        this.shadows = shadows;
        in_scattered = 0.0;
        transmittance = 1.0;
    }

    public float3 light()
    {
        return air.sun * in_scattered;
    }

    [mutating]
    void step(float t, float dt)
    {
        float3 position = origin + t * dir;
        float3 density = air.density(position);
        float2x3 scattering = air.scattering_of(density);
        float3 beam = air.transmittance(ColumnDensity(column_density_lut, position, sun));
        float3 gathered = air.multiple_scattering(position, sun);
        if (shadows)
        {
            float2 shadow = sun_shadow(to_bench(position));
            beam *= shadow.x;
            gathered *= shadow.y;
        }
        float3 in_scattering = mul(phases, scattering) * beam + (scattering[0] + scattering[1]) * gathered;
        float3 step_depth = air.extinction_of(density) * dt;
        float3 visible = float3(step_integral(step_depth.x), step_integral(step_depth.y), step_integral(step_depth.z)) * dt;
        in_scattered += transmittance * visible * in_scattering;
        transmittance *= exp(-step_depth);
    }

    // [t_start, t_end), by `segment_step_count` steps where `place_steps` puts them.
    // The step that `split` falls in is split there; `front` is left as the march was
    // at `split`.
    [mutating]
    public void march(float t_start, float t_end, float split, out AirMarch front)
    {
        front = this;
        if (!(t_end > t_start))
            return;
        uint step_count = segment_step_count(t_end - t_start);
        StepPlacement placement = place_steps(air, origin, dir, t_start, t_end);
        float t = t_start;
        for (uint i = 0; i < step_count; i++)
        {
            float step_end = i + 1 < step_count ? placement.t(float(i + 1) / float(step_count)) : t_end;
            if (split > t && split <= step_end)
            {
                step(lerp(t, split, jitter), split - t);
                front = this;
                t = split;
            }
            if (step_end > t)
                step(lerp(t, step_end, jitter), step_end - t);
            t = step_end;
        }
    }
};

// How far the ray from `origin` along `dir` runs through the air: to the planet, or
// out of the atmosphere; its start where it enters from above. With SCENE_NO_GROUND,
// rays below the horizon continue past sea level instead of stopping on a black planet.
public float2 air_span(float3 origin, float3 dir)
{
    float2 atmosphere = ray_sphere(origin, dir, ATMOSPHERE_RADIUS);
    float2 planet = ray_sphere(origin, dir, PLANET_RADIUS);
    if ((scene.config.x & SCENE_NO_GROUND) != 0)
        return float2(max(atmosphere.x, 0.0), planet.x > 0.0 ? min(atmosphere.y, planet.x + 250e3) : atmosphere.y);
    return float2(max(atmosphere.x, 0.0), planet.x > 0.0 ? planet.x : atmosphere.y);
}
