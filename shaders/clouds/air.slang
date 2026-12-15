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

    // Total Rayleigh + Mie scattering optical depth of `column_density`.
    public float3 scatter_depth(float3 column_density)
    {
        return rayleigh * (RAYLEIGH_ALBEDO * column_density.x) + mie * (AEROSOL_ALBEDO * column_density.y);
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

    // Direct solar irradiance at `world_pos` (planet-centred metres) towards `sun_dir`.
    public float3 sun_irradiance(float3 world_pos, float3 sun_dir)
    {
        return sun * transmittance(ColumnDensity(column_density_lut, world_pos, sun_dir));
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

    // From `origin`, planet-centred metres, along the unit `dir` for an explicit `sun_dir`.
    public __init(float3 origin, float3 dir, float3 sun_dir, float jitter, bool shadows)
    {
        air = Air();
        this.origin = origin;
        this.dir = dir;
        sun = sun_dir;
        float cos_theta = dot(dir, sun);
        phases = float2(rayleigh_phase(cos_theta), klein_nishina_phase(cos_theta, MIE_KLEIN_NISHINA_E));
        this.jitter = jitter;
        this.shadows = shadows;
        in_scattered = 0.0;
        transmittance = 1.0;
    }

    // From `origin`, planet-centred metres, along the unit `dir`; `jitter` in [0, 1)
    // places each step's sample within it.
    public __init(float3 origin, float3 dir, float jitter, bool shadows)
    {
        this = AirMarch(origin, dir, frame.sun_direction.xyz, jitter, shadows);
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
    // at `split` (before any planet surface hit at `t_end`).
    [mutating]
    public void march(float t_start, float t_end, float split, out AirMarch front, bool hit_ground = false, float ground_footprint_angle = 0.0)
    {
        front = this;
        if (t_end > t_start)
        {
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
        if (split >= t_end)
            front = this;
        float ground_albedo = scene.surface.x;
        if (hit_ground && ground_albedo > 0.0)
        {
            float3 p = origin + t_end * dir;
            float3 n = normalize(p);
            float cos_s = max(dot(n, sun), 0.0);
            ColumnDensity sun_col = ColumnDensity(column_density_lut, p, sun);
            float3 beam = air.transmittance(sun_col) * cos_s;
            float3 sky_irr = (sun_col.visible ? 0.5 * (1.0 - exp(-air.scatter_depth(sun_col.density))) * cos_s : float3(0.0))
                           + PI * air.multiple_scattering(p, sun);
            if (shadows)
            {
                float3 bp = to_bench(p);
                float penumbra = (1200.0 / max(cos_s, 0.05)) * (2.0 * SUN_ANGULAR_RADIUS);
                float footprint = ground_footprint_angle > 0.0
                    ? max(t_end * ground_footprint_angle, penumbra)
                    : penumbra;
                float2 shadow = sun_shadow_filtered(bp, footprint / bench.origin.w);
                beam *= shadow.x;
                sky_irr *= shadow.y;
            }
            in_scattered += transmittance * (ground_albedo / PI) * (beam + sky_irr);
        }
    }

    // Marches [t_start, t_end) accumulating BOTH unshadowed and cloud-shadowed radiance
    // along the exact same steps at the probe's position. Guaranteed 0 <= shadowed <= unshadowed
    // in every RGB channel, avoiding planet-curvature/horizon mismatch against `bench_sky`.
    public void march_shadow_pair(float t_start, float t_end, bool hit_ground, float ground_footprint_angle, out float3 unshadowed_light, out float3 shadowed_light)
    {
        float3 in_unshadowed = 0.0;
        float3 in_shadowed = 0.0;
        float3 T = 1.0;
        if (t_end > t_start)
        {
            uint step_count = segment_step_count(t_end - t_start);
            StepPlacement placement = place_steps(air, origin, dir, t_start, t_end);
            float t = t_start;
            for (uint i = 0; i < step_count; i++)
            {
                float step_end = i + 1 < step_count ? placement.t(float(i + 1) / float(step_count)) : t_end;
                float dt = step_end - t;
                if (dt > 0.0)
                {
                    float3 position = origin + lerp(t, step_end, jitter) * dir;
                    float3 density = air.density(position);
                    float2x3 scattering = air.scattering_of(density);
                    float3 beam = air.transmittance(ColumnDensity(column_density_lut, position, sun));
                    float3 gathered = air.multiple_scattering(position, sun);
                    float3 single_term = mul(phases, scattering) * beam;
                    float3 multi_term = (scattering[0] + scattering[1]) * gathered;
                    float2 shadow = sun_shadow(to_bench(position));
                    float3 step_depth = air.extinction_of(density) * dt;
                    float3 visible = float3(step_integral(step_depth.x), step_integral(step_depth.y), step_integral(step_depth.z)) * dt;
                    in_unshadowed += T * visible * (single_term + multi_term);
                    in_shadowed += T * visible * (single_term * shadow.x + multi_term * shadow.y);
                    T *= exp(-step_depth);
                }
                t = step_end;
            }
        }
        float ground_albedo = scene.surface.x;
        if (hit_ground && ground_albedo > 0.0)
        {
            float3 p = origin + t_end * dir;
            float3 n = normalize(p);
            float cos_s = max(dot(n, sun), 0.0);
            ColumnDensity sun_col = ColumnDensity(column_density_lut, p, sun);
            float3 beam = air.transmittance(sun_col) * cos_s;
            float3 sky_irr = (sun_col.visible ? 0.5 * (1.0 - exp(-air.scatter_depth(sun_col.density))) * cos_s : float3(0.0))
                           + PI * air.multiple_scattering(p, sun);
            float3 bp = to_bench(p);
            float penumbra = (1200.0 / max(cos_s, 0.05)) * (2.0 * SUN_ANGULAR_RADIUS);
            float footprint = ground_footprint_angle > 0.0
                ? max(t_end * ground_footprint_angle, penumbra)
                : penumbra;
            float2 shadow = sun_shadow_filtered(bp, footprint / bench.origin.w);
            float3 scale = T * (ground_albedo / PI);
            in_unshadowed += scale * (beam + sky_irr);
            in_shadowed += scale * (beam * shadow.x + sky_irr * shadow.y);
        }
        unshadowed_light = air.sun * in_unshadowed;
        shadowed_light = air.sun * in_shadowed;
    }
};

// How far the ray from `origin` along `dir` runs through the air: to the planet, or
// out of the atmosphere; its start where it enters from above.
public float2 air_span(float3 origin, float3 dir)
{
    float2 atmosphere = ray_sphere(origin, dir, ATMOSPHERE_RADIUS);
    float2 planet = ray_sphere(origin, dir, PLANET_RADIUS);
    return float2(max(atmosphere.x, 0.0), planet.x > 0.0 ? planet.x : atmosphere.y);
}

public bool air_hits_ground(float3 origin, float3 dir)
{
    return ray_sphere(origin, dir, PLANET_RADIUS).x > 0.0;
}
