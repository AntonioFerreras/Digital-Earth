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
import atmosphere.solar_disk;
import atmosphere.step_placement;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.sphere_pool;
import common.constants;
import common.geometry;
import shared.bindings;
import shared.uniforms;

// Rows below AIR_COEFFICIENTS_ROW: the multiple-scattering table, at the spectral
// table's (u, v), per unit of the sun's irradiance in RGB, with the
// response to a change in ground albedo in alpha. That row: at x
// AIR_SUN the sun's irradiance above the air, then the Rayleigh, Mie and ozone
// extinction at unit density.
public Texture2D<float4> bench_air;
public static const uint AIR_COEFFICIENTS_ROW = MULTIPLE_SCATTERING_LUT_SIZE.y;
public static const uint2 BENCH_AIR_SIZE = uint2(MULTIPLE_SCATTERING_LUT_SIZE.x, AIR_COEFFICIENTS_ROW + 1);
public static const uint AIR_SUN = 0;
public static const uint AIR_RAYLEIGH = 1;
public static const uint AIR_MIE = 2;
public static const uint AIR_OZONE = 3;

// Sunlight averaged over the visible disk. Index rows by the sine of
// the horizon dip and reserve the last two for cosine-weighted ground
// illumination. The square-root column mapping resolves the penumbra.
public Texture2D<float4> bench_solar;
public static const float MAX_DIP = sqrt(1.0 - (PLANET_RADIUS / ATMOSPHERE_RADIUS) * (PLANET_RADIUS / ATMOSPHERE_RADIUS));

float solar_u(float mu, float dip)
{
    float start = -dip - SUN_ANGULAR_RADIUS;
    return sqrt(saturate((mu - start) / (1.0 - start)));
}

public float3 solar_transmission(float3 position, float3 sun)
{
    uint w, h;
    bench_solar.GetDimensions(w, h);
    float radius = length(position);
    float r = clamp(radius, PLANET_RADIUS, ATMOSPHERE_RADIUS);
    float dip = horizon_dip(r);
    float2 uv = float2(solar_u(dot(position, sun) / radius, dip), saturate(dip / MAX_DIP));
    float2 size = float2(w, h);
    return bench_solar.SampleLevel(linear_clamp, (uv * (size - float2(1, 3)) + 0.5) / size, 0.0).rgb;
}

public float3 solar_ground(float mu, bool scattered)
{
    uint w, h;
    bench_solar.GetDimensions(w, h);
    float2 xy = float2(solar_u(mu, 0.0) * float(w - 1), float(h - (scattered ? 1 : 2)));
    return bench_solar.SampleLevel(linear_clamp, (xy + 0.5) / float2(w, h), 0.0).rgb;
}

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

    // Relative scattering per channel for light redirected by high air.
    public float3 rayleigh_tint()
    {
        return saturate(rayleigh / max(rayleigh.b, 1e-10));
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

    // Direct solar irradiance at `world_pos` (planet-centred metres) towards `sun_dir`.
    public float3 sun_irradiance(float3 world_pos, float3 sun_dir)
    {
        return sun * solar_transmission(world_pos, sun_dir);
    }

    // The isotropic radiance of all scattering orders above the first at `position`
    // for the sun towards `sun_direction`, per unit of the sun's irradiance.
    public float3 multiple_scattering(float3 position, float3 sun_direction)
    {
        // Within the table's rows, which end where the coefficients' begin.
        float2 uv = MultipleScatteringLookup(position, sun_direction).uv;
        float v = clamp(uv.y * float(AIR_COEFFICIENTS_ROW), 0.5, float(AIR_COEFFICIENTS_ROW) - 0.5) / float(BENCH_AIR_SIZE.y);
        float4 value = bench_air.SampleLevel(linear_clamp, float2(uv.x, v), 0.0);
        return max(0.0, value.rgb + (scene.surface.x - MULTIPLE_SCATTERING_GROUND_ALBEDO) * value.a);
    }
};

// The air's light and transmittance along a ray, marched a segment at a time, in
// order: the sun's single scattering, by Rayleigh's and Mie's phases, and the
// multiple-scattering table's light. The camera and sky probes use the
// same transport. Probes also need an unshadowed path for comparison.
public struct AirMarch
{
    public Air air;
    float3 origin;
    float3 dir;
    float3 sun;
    float2 phases;
    float forward_share;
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
        // The isotropic table loses the part of the aerosol lobe that
        // keeps light travelling nearly straight along long, hazy paths.
        // Retain that part on the ray, tapering it out inside the solar
        // aureole where the narrow direct peak already dominates.
        forward_share = 0.43 * smoothstep(0.0, 0.025, 1.0 - cos_theta);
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

    // Approximate the change in hemispheric albedo when the lower
    // hemisphere contains sunlit cloud tops. Average over the field to
    // avoid imprinting individual clouds on diffuse light. A small field
    // occupies only part of the footprint, which spans several km.
    float cloud_reflection(float3 position)
    {
        if (pool.counts.z == 0) return 0.0;
        float radius = pool.drift.w > 0.0 ? pool.far.w : 0.5 * float(pool.counts.z) * pool.sky.x;
        float range = length(position.xz - frame.camera_position.xz);
        float field = saturate((radius * bench.origin.w - range) / 10000.0);
        float above = smoothstep(-500.0, 1200.0, length(position) - length(bench.centre.xyz));
        // Tile occupancy is only a proxy for cover. Use a mean cloud
        // albedo of 0.6 and replace the ground under the covered fraction.
        return field * above * pool.cover.x * 0.8 * (0.60 - scene.surface.x);
    }

    void lighting(float3 position, float dt, out float3 step_depth, out float3 clear, out float3 lit)
    {
        float3 density = air.density(position);
        float2x3 scattering = air.scattering_of(density);
        float3 beam = solar_transmission(position, sun);
        float3 gathered = air.multiple_scattering(position, sun);
        float mu_s = dot(normalize(position), sun);
        float grazing_sun = 1.0 - smoothstep(0.0, 0.09, abs(mu_s));
        // Empirical twilight compensation for the isotropic sky table.
        gathered *= 1.0 + 0.35 * grazing_sun;
        // Remove the retained lobe from both diffuse scattering and
        // extinction. The solar column and single-scatter phase stay intact.
        float3 forward = forward_share * scattering[1];
        step_depth = (air.extinction_of(density) - forward) * dt;
        float3 direct = mul(phases, scattering) * beam;
        float3 diffuse = scattering[0] + scattering[1] - forward;
        clear = direct + diffuse * gathered;
        lit = clear;
        if (shadows)
        {
            float3 shadow = sun_shadow(to_bench(position));
            float mu = saturate(mu_s);
            float blocked = 1.0 - shadow.x;
            // At twilight ice also intercepts light scattered from the
            // neighbouring sky. Shorter wavelengths receive more fill
            // from Rayleigh scattering above the ice.
            float grazing = 1.0 - smoothstep(0.0, 0.25, mu);
            float twilight = 1.0 - smoothstep(0.0, 0.09, mu);
            float3 fill = air.rayleigh_tint();
            float3 ice_loss = (1.0 - shadow.z) * twilight * (1.35 - 0.90 * fill);
            gathered *= shadow.y * (1.0 - 0.62 * grazing * max(ice_loss, blocked * saturate(4.0 * beam)));

            // Approximate the diffuse return from the intercepted beam
            // below the deck and the Lambertian reflection above it.
            float returned = blocked * saturate(2.0 * mu) * 0.8 * ISOTROPIC_PHASE;
            gathered += beam * mu * (returned + cloud_reflection(position) * (0.5 / PI));
            lit = direct * shadow.x + diffuse * max(0.0, gathered);
        }
    }

    [mutating]
    void step(float t, float dt)
    {
        float3 step_depth, unused, in_scattering;
        lighting(origin + t * dir, dt, step_depth, unused, in_scattering);
        float3 visible = float3(step_integral(step_depth.x), step_integral(step_depth.y), step_integral(step_depth.z)) * dt;
        in_scattered += transmittance * visible * in_scattering;
        transmittance *= exp(-step_depth);
    }

    // [t_start, t_end), by `segment_step_count` steps where `place_steps` puts them.
    // The step that `split` falls in is split there; `front` is left as the march was
    // at `split` (before any planet surface hit at `t_end`).
    [mutating]
    public void march(float t_start, float t_end, float split, out AirMarch front, bool hit_ground = false, float ground_footprint_angle = 0.0,
                      float ice_t = -1.0, float4 ice = 0.0)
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
                // Insert the ice at its optical centroid. The cloud split
                // can fall on either side of it, even within the same step.
                if (ice_t > t && ice_t <= step_end)
                {
                    if (split > t && split < ice_t)
                    {
                        step(lerp(t, split, jitter), split - t);
                        front = this;
                        t = split;
                    }
                    step(lerp(t, ice_t, jitter), ice_t - t);
                    in_scattered += transmittance * ice.rgb;
                    transmittance *= 1.0 - ice.a;
                    t = ice_t;
                    if (split == ice_t) front = this;
                }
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
            float cos_s = dot(n, sun);
            float3 beam = solar_ground(cos_s, false);
            float3 sky_irr = solar_ground(cos_s, true) + PI * air.multiple_scattering(p, sun);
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

    // Compare the same ray through clear air and through the actual sky.
    // Only the latter sees ice, which may brighten the ray as well as obscure it.
    public void march_shadow_pair(float t_start, float t_end, bool hit_ground, float ground_footprint_angle,
                                  float ice_t, float4 ice, out float3 unshadowed_light, out float3 shadowed_light)
    {
        float ice_transmission = 1.0;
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
                    float3 step_depth, clear, lit;
                    lighting(position, dt, step_depth, clear, lit);
                    float3 visible = float3(step_integral(step_depth.x), step_integral(step_depth.y), step_integral(step_depth.z)) * dt;
                    in_unshadowed += T * visible * clear;
                    float3 lit_length = ice_transmission * visible;
                    if (ice_t > t && ice_t <= step_end)
                    {
                        // Split the constant-density step analytically. T tracks
                        // air alone so the clear-sky denominator stays unchanged.
                        float front = ice_t - t;
                        float3 tau = step_depth * (front / dt);
                        float3 before = front * float3(step_integral(tau.x), step_integral(tau.y), step_integral(tau.z));
                        in_shadowed += T * exp(-tau) * ice.rgb;
                        ice_transmission = 1.0 - ice.a;
                        lit_length = lerp(visible, before, ice.a);
                    }
                    in_shadowed += T * lit_length * lit;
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
            float cos_s = dot(n, sun);
            float3 beam = solar_ground(cos_s, false);
            float3 sky_irr = solar_ground(cos_s, true) + PI * air.multiple_scattering(p, sun);
            float3 bp = to_bench(p);
            float penumbra = (1200.0 / max(cos_s, 0.05)) * (2.0 * SUN_ANGULAR_RADIUS);
            float footprint = ground_footprint_angle > 0.0
                ? max(t_end * ground_footprint_angle, penumbra)
                : penumbra;
            float2 shadow = sun_shadow_filtered(bp, footprint / bench.origin.w);
            float3 scale = T * (ground_albedo / PI);
            in_unshadowed += scale * (beam + sky_irr);
            in_shadowed += scale * ice_transmission * (beam * shadow.x + sky_irr * shadow.y);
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
