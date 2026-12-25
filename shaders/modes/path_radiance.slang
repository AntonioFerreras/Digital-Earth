// Spectral volumetric path tracing of the planet, one wavelength bundle
// (spectral/cie.slang) per path: delta tracking through the Rayleigh, aerosol,
// and ozone media and the cloud shell, next-event estimation towards the sun cone
// with the media's transmittance from the column-density table and the clouds'
// ratio-tracked, phase sampling, the surface of earth/surface.slang with a
// BRDF-sampled bounce, and Russian roulette. `scene` flags select between the
// textured and the symmetric scene (shared/uniforms.slang).
//
// One member of the bundle, the hero, decides every collision, and each
// member's estimate is weighted by spectral MIS (Wilkie et al. 2014, "Hero
// Wavelength Spectral Sampling"; pbrt-v4's VolPathIntegrator): the balance
// heuristic over the bundle's members as heroes. That needs every member to be
// the hero equally often, so the hero is drawn uniformly per path. All members
// share one majorant, so free-flight distances have the same density for every
// member and only the collision events' probabilities differ.
//
// Importing this module declares the globals of shared/bindings.slang and
// shared/earth_bindings.slang, which the kernel must bind.

module path_radiance;

import atmosphere.path_transport;
import common.constants;
import common.geometry;
import common.ray_cone;
import common.rng;
import common.sampling;
import earth.brdf;
import earth.cloud_shell;
import earth.clouds;
import earth.maps;
import earth.surface;
import shared.bindings;
import shared.earth_bindings;
import shared.uniforms;
import spectral.cie;
import spectral.planck;
import spectral.uplift;

static const float RATIO_TRACKING_CUTOFF = 1e-5;
static const float ROULETTE_PROBABILITY_MIN = 0.05;

struct Media
{
    PathAir air;
    CloudMedium clouds;

    __init(SceneUniforms scene, Spectrum wavelength)
    {
        air = PathAir(scene, wavelength, (scene.config.x & SCENE_CLOUDS_ONLY) != 0);
        clouds = CloudMedium(scene);
    }
};

// Delta tracking through the clouds' two passes: the first real collision before
// `t_surface`, and whether the particle there scatters or absorbs. Each stretch of a
// pass has its own majorant, and a free flight that leaves the stretch restarts at
// its end.
Interaction track_clouds(float3 pos, float3 dir, float t_surface, Media media, inout Rng rng)
{
    Interaction interaction = { Event.None, 0.0, CLOUD };
    float4 segments = cloud_segments(pos, dir, t_surface);
    for (uint i = 0; i < 2; i++)
    {
        float2 segment = i == 0 ? segments.xy : segments.zw;
        if (!(segment.x < segment.y))
            continue;
        CloudPass pass = CloudPass(pos, dir, segment.x, segment.y, media.clouds);
        float t = pass.start;
        while (true)
        {
            while (pass.majorant > 0.0)
            {
                float4 u = rng.next4();
                t -= log(1.0 - u.x) / pass.majorant;
                if (t >= pass.stop)
                    break;
                if (u.y * pass.majorant < pass.extinction(t, media.clouds))
                {
                    interaction.event = u.z < CLOUD_ALBEDO ? Event.Scatter : Event.Absorb;
                    interaction.t = t;
                    return interaction;
                }
            }
            if (pass.stop >= pass.end)
                break;
            t = pass.stop;
            pass.advance(media.clouds);
        }
    }
    return interaction;
}

// The nearest collision and, in `t_surface`, the surface hit in front of it or
// SURFACE_MISS. The cloud collision comes first, sampled up to the planet sphere,
// beyond which no terrain lies; the terrain is searched only in front of it, and the
// RMO tracking stops at whichever is nearer, so that `weights` observes only the
// collisions on the path.
Interaction sample_interaction(float3 pos, float3 dir, RayCone cone, Media media, SceneUniforms scene,
                               inout Rng rng, inout SpectralWeights weights, out float t_surface)
{
    Interaction cloud = { Event.None, 0.0, CLOUD };
    if (media.clouds.active())
        cloud = track_clouds(pos, dir, ray_sphere(pos, dir, PLANET_RADIUS).x, media, rng);
    t_surface = intersect_surface(pos, dir, scene, cone, cloud.event != Event.None ? cloud.t : FLOAT_MAX);
    if (t_surface >= 0.0)
        cloud.event = Event.None;
    float2 segment = atmosphere_segment(pos, dir, t_surface);
    if (cloud.event != Event.None)
        segment.y = min(segment.y, cloud.t);
    Interaction interaction = track_rmo(pos, dir, segment, media.air, rng, weights);
    return interaction.event == Event.None ? cloud : interaction;
}

// Every member's transmittance towards the unit `dir`: exact through the RMO media
// from the column-density table, ratio-tracked through the clouds.
Spectrum transmittance(float3 pos, float3 dir, Media media, inout Rng rng)
{
    Spectrum result = air_transmittance(pos, dir, media.air);
    if (!any(result >= RATIO_TRACKING_CUTOFF))
        return 0.0;
    if (!media.clouds.active())
        return result;
    float4 segments = cloud_segments(pos, dir, SURFACE_MISS);
    float cloud = 1.0;
    for (uint i = 0; i < 2; i++)
    {
        float2 segment = i == 0 ? segments.xy : segments.zw;
        if (!(segment.x < segment.y))
            continue;
        CloudPass pass = CloudPass(pos, dir, segment.x, segment.y, media.clouds);
        float t = pass.start;
        while (cloud >= RATIO_TRACKING_CUTOFF)
        {
            while (pass.majorant > 0.0 && cloud >= RATIO_TRACKING_CUTOFF)
            {
                t -= log(1.0 - rng.next4().x) / pass.majorant;
                if (t >= pass.stop)
                    break;
                cloud *= 1.0 - pass.extinction(t, media.clouds) / pass.majorant;
            }
            if (pass.stop >= pass.end)
                break;
            t = pass.stop;
            pass.advance(media.clouds);
        }
    }
    return result * cloud;
}

public struct PathSample
{
    // Per bundle member, MIS weighted; finite and non-negative.
    public Spectrum radiance;
    // The ray left the atmosphere without any interaction; its `sky_radiance` is
    // not in `radiance`.
    public bool escaped;
};

// One path's estimate of the spectral radiance (the original's units) arriving
// at `pos` from the unit direction `-dir` at the bundle's `wavelength`s in nm, lit
// by a sun in the unit direction `sun`. It draws from `rng` only, so callers
// choose the sample keying. An estimate of XYZ is mul(WavelengthBundle.xyz_weight,
// radiance) (spectral/cie.slang).
//
// For the full estimate, add `sky_radiance(dir, sun, ...)` when `escaped`; a
// caller that canonicalized the ray passes the world `dir` and `sun` there, since
// the uvwz round trip cannot place the sun disk to a fraction of a degree.
// Requires the globals of shared/bindings.slang (LUT buffers) and, when `scene`
// sets SCENE_EARTH_MAPS, SCENE_TERRAIN, or SCENE_CLOUDS, those of
// shared/earth_bindings.slang.
public PathSample path_radiance(float3 pos, float3 dir, float3 sun, Spectrum wavelength, RayCone camera_cone,
                                inout Rng rng, SceneUniforms scene)
{
    RayCone cone = camera_cone;
    float cos_sun_radius = cos(SUN_ANGULAR_RADIUS);
    Spectrum sun_irradiance;
    [ForceUnroll]
    for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
        sun_irradiance[k] = solar_irradiance(wavelength[k]);
    Media media = Media(scene, wavelength);

    Spectrum radiance = 0.0;
    // The path's measurement over its density, except for the factors the
    // collisions put into `weights`.
    Spectrum throughput = 1.0;
    SpectralWeights weights = SpectralWeights(rng.next4().x);
    PathSample sample;
    sample.escaped = false;
    for (uint bounce = 0; bounce < scene.config.y; bounce++)
    {
        if (bounce >= CLOUD_DEEP_BOUNCE)
            media.clouds.extinction = CLOUD_EXTINCTION_DEEP;
        float t_surface;
        Interaction interaction = sample_interaction(pos, dir, cone, media, scene, rng, weights, t_surface);
        float3 light = sample_cone(rng.next4().xy, cos_sun_radius, sun);

        if (interaction.event == Event.Absorb)
            break;
        if (interaction.event == Event.Scatter)
        {
            float3 scatter_pos = pos + interaction.t * dir;
            PhaseChoice phase = PhaseChoice(interaction.id, bounce, bounce >= CLOUD_DEEP_BOUNCE);
            // The heightfield's shadow is negligible at atmosphere heights.
            if (!(ray_sphere(scatter_pos, light, PLANET_RADIUS).y > 0.0))
            {
                Spectrum sun_transmittance = transmittance(scatter_pos, light, media, rng);
                radiance += throughput * weights.ratio * sun_transmittance * sun_irradiance *
                            phase.evaluate(dot(dir, light));
            }
            float weight;
            dir = phase.sample(rng.next4().xyz, dir, weight);
            pos = scatter_pos;
            cone.advance(interaction.t, VOLUME_SCATTER_SPREAD);
            throughput *= weight;
        }
        else if (t_surface > 0.0)
        {
            float3 surface_pos = pos + t_surface * dir;
            RayCone footprint = { cone.width_at(t_surface), cone.spread, cone.streams };
            SurfaceSample s = sample_surface(surface_pos, footprint, scene);
            float3 lifted = offset_surface_point(surface_pos, scene);
            float3 view = -dir;
            // The sun ray starts as wide as the surface it leaves.
            RayCone sun_cone = { cone.width_at(t_surface), cone.spread, false };
            bool sun_visible = surface_visible(lifted, light, scene, sun_cone);
            Spectrum sun_transmittance = sun_visible ? transmittance(lifted, light, media, rng) : Spectrum(0.0);
            BounceSample bounce = sample_bounce(s, view, rng.next4().xyz, scene);
            [ForceUnroll]
            for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
            {
                Reflectance albedo = surface_reflectance(s, srgb_to_spectrum_basis, wavelength[k]);
                SurfaceResponse direct = surface_brdf(s, albedo, view, light, scene);
                float lit = surface_emission(s, wavelength[k], scene) +
                            sun_transmittance[k] * sun_irradiance[k] * direct.brdf * direct.n_dot_l;
                radiance[k] += throughput[k] * weights.ratio[k] * lit;
                SurfaceResponse bounced = surface_brdf(s, albedo, view, bounce.dir, scene);
                throughput[k] *= bounce.pdf > 0.0 ? bounced.brdf * bounced.n_dot_l / bounce.pdf : 0.0;
            }
            if (!(bounce.pdf > 0.0))
                break;
            dir = bounce.dir;
            pos = lifted;
            cone.advance(t_surface, SURFACE_BOUNCE_SPREAD);
        }
        else
        {
            sample.escaped = bounce == 0;
            break;
        }

        if (bounce >= scene.config.z)
        {
            Spectrum weighted = throughput * weights.ratio;
            float weighted_max = 0.0;
            [ForceUnroll]
            for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
                weighted_max = max(weighted_max, weighted[k]);
            float termination = max(ROULETTE_PROBABILITY_MIN, 1.0 - weighted_max);
            if (rng.next4().x < termination)
                break;
            throughput /= 1.0 - termination;
        }
    }


    [ForceUnroll]
    for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
        sample.radiance[k] = isfinite(radiance[k]) && radiance[k] > 0.0 ? radiance[k] : 0.0;
    return sample;
}

// What a ray escaping in the unit direction `dir` sees at the bundle's `wavelength`s:
// the sun disk around the unit `sun` and, with SCENE_STARS, the star map.
public Spectrum sky_radiance(float3 dir, float3 sun, Spectrum wavelength, SceneUniforms scene)
{
    bool sun_disk = dot(sun, dir) > cos(SUN_ANGULAR_RADIUS);
    bool stars = (scene.config.x & SCENE_STARS) != 0;
    float3 stars_srgb = stars ? sample_tiled(earth_stars, earth_maps.stars, sphere_uv(dir)).rgb : float3(0.0);
    Spectrum radiance;
    [ForceUnroll]
    for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
    {
        float sun_radiance = planck(SUN_TEMPERATURE, wavelength[k]);
        radiance[k] = sun_disk ? sun_radiance : 0.0;
        if (stars)
        {
            radiance[k] += srgb_to_spectrum(srgb_to_spectrum_basis, stars_srgb, wavelength[k]) * sun_radiance *
                           scene.surface.w;
        }
    }
    return radiance;
}
