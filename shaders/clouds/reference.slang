// The bench path tracer shares Earth's atmosphere, but uses the bench's
// actual voxel field, procedural ice and uniform Lambertian planet.
module reference;

import atmosphere.path_transport;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.cirrus;
import common.constants;
import common.geometry;
import common.rng;
import common.sampling;
import shared.bindings;
import shared.uniforms;
import spectral.cie;
import spectral.planck;

static const uint ICE = CLOUD + 1;

// Keep the position in the local frame across short droplet flights. In
// planet-centred floats each such step could lose half a metre of height.
// Compare distances in metres and only update spectral weights up to the
// nearest grey collision or the ground, just as in modes/path_radiance.
Interaction next_hit(float3 pos, float3 world, float3 dir, uint cascade, float extinction, bool sky,
                     PathAir air, inout Rng rng, inout SpectralWeights weights, out float ground)
{
    ground = ray_sphere(world, dir, PLANET_RADIUS).x;
    float2 span = atmosphere_segment(world, dir, ground);
    Interaction hit = { Event.None, span.y, CLOUD };
    float t = brick_collision(pos, dir, cascade, extinction, rng);
    if (t >= 0.0 && t * bench.origin.w < hit.t)
    {
        hit.event = Event.Scatter;
        hit.t = t * bench.origin.w;
    }
    if (!sky) return hit;
    float ice = track_ice(world, dir, hit.t, false, rng);
    if (ice >= 0.0)
    {
        hit.event = Event.Scatter;
        hit.id = ICE;
        hit.t = ice;
    }
    span.y = hit.t;
    Interaction gas = track_rmo(world, dir, span, air, rng, weights);
    return gas.event == Event.None ? hit : gas;
}

// No baked cloud shadows or sky light. As on Earth the clear solar beam
// uses the column density integral, even in the direct-only diagnostic.
Spectrum beam(float3 pos, float3 world, float3 light, uint cascade, float extinction, bool sky,
              PathAir air, inout Rng rng)
{
    Spectrum clear = air_transmittance(world, light, air);
    if (!any(clear > 0.0)) return 0.0;
    float cloud = brick_transmittance(pos, light, cascade, extinction, rng);
    if (sky && cloud > 0.0)
        cloud *= track_ice(world, light, FLOAT_MAX, true, rng);
    return clear * cloud;
}

public float3 reference_radiance(float3 pos, float3 dir, float extinction, inout Rng rng)
{
    bool sky = (bench.options.z & CLOUD_BENCH_SKY) != 0;
    bool sun = (bench.options.z & CLOUD_BENCH_SUN) != 0;
    WavelengthBundle w = sample_wavelength_bundle(cie, rng.next4().x);
    PathAir air = PathAir(scene, w.wavelength, false);
    SpectralWeights weights = SpectralWeights(rng.next4().x);
    Spectrum irradiance;
    [ForceUnroll]
    for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
        irradiance[k] = solar_irradiance(w.wavelength[k]);

    Spectrum radiance = 0.0;
    float throughput = 1.0;
    uint cascade = 0;
    for (uint bounce = 0; bounce < bench.options.y; ++bounce)
    {
        float3 world = bench.origin.xyz + pos * bench.origin.w;
        float ground;
        Interaction hit = next_hit(pos, world, dir, cascade, extinction, sky, air, rng, weights, ground);
        if (hit.event == Event.Absorb) break;
        // The bench compares scattered radiance only. Neither view draws the solar disk.
        bool surface = hit.event == Event.None;
        if (surface && (!sky || ground < 0.0 || scene.surface.x <= 0.0)) break;

        pos += (hit.t / bench.origin.w) * dir;
        world = bench.origin.xyz + pos * bench.origin.w;
        float3 light = sample_cone(rng.next4().xy, cos(SUN_ANGULAR_RADIUS), frame.sun_direction.xyz);
        float mu = dot(dir, light);
        PhaseChoice phase = PhaseChoice(hit.id, bounce, false);
        float response;
        float3 normal = 0.0;
        if (surface)
        {
            normal = normalize(world);
            world = normal * (PLANET_RADIUS + 1.0);
            pos = to_bench(world);
            response = scene.surface.x * max(0.0, dot(normal, light)) / PI;
        }
        else if (hit.id == ICE)
            response = ice_phase(mu);
        else
            response = (sun || hit.id != CLOUD) ? phase.evaluate(mu) : 0.0;
        cascade = cascade_of(pos, cascade);
        if (response > 0.0)
            radiance += throughput * weights.ratio * response * beam(pos, world, light, cascade, extinction, sky, air, rng);

        float3 u = rng.next4().xyz;
        if (surface)
        {
            dir = sample_hemisphere_cosine(u.xy, normal);
            throughput *= scene.surface.x;
        }
        else if (hit.id == ICE)
            dir = sample_ice_phase(u, dir);
        else
        {
            float weight;
            dir = phase.sample(u, dir, weight);
            throughput *= weight;
        }
        // The bench droplets are conservative. Avoid roulette on those
        // long walks, but thin paths attenuated by the ground or phase PDF.
        if (throughput < 0.25)
        {
            if (rng.next4().x >= throughput) break;
            throughput = 1.0;
        }
    }
    return xyz_to_rec709(mul(w.xyz_weight, radiance * irradiance));
}
