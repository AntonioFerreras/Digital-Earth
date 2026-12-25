// Spectral transport shared by the Earth and cloud bench path tracers.
// Clouds and surfaces differ between the two, but free flights in the air,
// spectral MIS and the scattering laws are the same.
module path_transport;

import atmosphere.media;
import atmosphere.phase;
import atmosphere.scattering_luts;
import common.constants;
import common.geometry;
import common.rng;
import common.sampling;
import shared.bindings;
import shared.uniforms;
import spectral.cie;

// Interaction ids: Rayleigh, aerosol, and ozone index the media's columns; then the cloud.
public static const uint RAYLEIGH = 0;
public static const uint MIE = 1;
public static const uint OZONE = 2;
public static const uint CLOUD = 3;
static const float3 SCATTERING_ALBEDO = float3(RAYLEIGH_ALBEDO, AEROSOL_ALBEDO, OZONE_ALBEDO);

public enum Event
{
    None,
    Absorb,
    Scatter,
};

public struct Interaction
{
    public Event event;
    public float t;
    public uint id;
};

// What one path's bundle sees of the media.
public struct PathAir
{
    SpectralMediumBundle rmo;
    // Bounds every member's extinction, so that all members share the free flights.
    float rmo_majorant;

    public __init(SceneUniforms scene, Spectrum wavelength, bool remove_air)
    {
        rmo = SpectralMediumBundle(ozone_cross_section, ozone_profile, wavelength, scene.media, asfloat(scene.config.w));
        if (remove_air)
            rmo.remove();
        // Rayleigh and aerosol densities peak at sea level.
        float3 density_max = float3(rayleigh_density(0.0, rmo.first.rayleigh_sea_level_density),
                                    mie_density(0.0, rmo.first.turbidity), ozone_density_max(ozone_profile));
        Spectrum majorants = mul(rmo.extinction, density_max);
        rmo_majorant = 0.0;
        [ForceUnroll]
        for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
            rmo_majorant = max(rmo_majorant, majorants[k]);
    }
};

// The balance heuristic's weights (spectral MIS): every member's path density
// over the hero's, scaled to a mean of 1 after each event so that long tracks
// stay in range.
public struct SpectralWeights
{
    public Spectrum ratio;
    // One-hot on the member whose probabilities decide the collisions. Indexing by
    // a varying member instead would move the bundle's vectors to local memory.
    Spectrum hero;

    // The hero drawn from the uniform number `u`.
    public __init(float u)
    {
        ratio = 1.0;
        uint index = min(uint(u * float(BUNDLE_WAVELENGTH_COUNT)), uint(BUNDLE_WAVELENGTH_COUNT - 1));
        [ForceUnroll]
        for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
            hero[k] = k == index ? 1.0 : 0.0;
    }

    // Applies an event whose probability for each member is proportional to `density`.
    [mutating]
    void observe(Spectrum density)
    {
        ratio *= density / dot(density, hero);
        ratio /= dot(ratio, Spectrum(1.0 / float(BUNDLE_WAVELENGTH_COUNT)));
    }
};

// The atmosphere along the ray up to the surface hit `t_surface` (or SURFACE_MISS),
// as (start, end); empty (end <= start) when the ray misses the atmosphere.
public float2 atmosphere_segment(float3 pos, float3 dir, float t_surface)
{
    float2 t = ray_sphere(pos, dir, ATMOSPHERE_RADIUS);
    return float2(max(t.x, 0.0), t_surface >= 0.0 ? t_surface : t.y);
}

// Delta tracking through the RMO media over `segment` at the hero member of
// `weights`: the first real collision and whether the particle there scatters or
// absorbs. `weights` observes every tentative collision.
public Interaction track_rmo(float3 pos, float3 dir, float2 segment, PathAir media, inout Rng rng,
                      inout SpectralWeights weights)
{
    Interaction interaction = { Event.None, segment.y, 0 };
    float majorant = media.rmo_majorant;
    // Without air no flight ends inside the segment, and a zero majorant would loop.
    if (!(majorant > 0.0))
        return interaction;
    float t = segment.x;
    while (true)
    {
        float4 u = rng.next4();
        t -= log(1.0 - u.x) / majorant;
        if (t >= segment.y)
            break;
        float3 density = media.rmo.first.density(pos + t * dir);
        Spectrum extinction = mul(media.rmo.extinction, density);
        float threshold = u.y * majorant;
        if (threshold < dot(extinction, weights.hero))
        {
            float3 hero = mul(weights.hero, media.rmo.extinction) * density;
            uint id = threshold < hero.x ? RAYLEIGH : threshold < hero.x + hero.y ? MIE : OZONE;
            float3 medium = float3(float(id == RAYLEIGH), float(id == MIE), float(id == OZONE));
            // Scattering or absorbing takes the same share of each member's collisions.
            weights.observe(mul(media.rmo.extinction, density * medium));
            interaction.event = u.z < dot(SCATTERING_ALBEDO, medium) ? Event.Scatter : Event.Absorb;
            interaction.t = t;
            interaction.id = id;
            break;
        }
        weights.observe(majorant - extinction);
    }
    return interaction;
}

// How the phase function of a collision is chosen on bounce `bounce`.
public struct PhaseChoice
{
    public uint id;
    // After the first scatter the aerosol switches from Klein-Nishina to
    // Henyey-Greenstein and clouds to their broader peak.
    bool reduce_peak;
    // Earth's deep bounces see clouds as isotropic. The bench keeps their phase.
    bool isotropic_cloud;

    public __init(uint id, uint bounce, bool isotropic_cloud)
    {
        this.id = id;
        reduce_peak = bounce > 0;
        this.isotropic_cloud = isotropic_cloud;
    }

    public float evaluate(float cos_theta)
    {
        if (id == RAYLEIGH)
            return rayleigh_phase(cos_theta);
        if (id == MIE)
            return reduce_peak ? hg_phase(cos_theta, MIE_HG_G) : klein_nishina_phase(cos_theta, MIE_KLEIN_NISHINA_E);
        return isotropic_cloud ? ISOTROPIC_PHASE : cloud_phase(cos_theta, reduce_peak);
    }

    // A new direction for propagation `dir`; `weight` is phase / pdf.
    public float3 sample(float3 u, float3 dir, out float weight)
    {
        weight = 1.0;
        if (id == RAYLEIGH)
        {
            float3 sampled = sample_sphere_uniform(u.xy);
            weight = rayleigh_phase(dot(dir, sampled)) * 4.0 * PI;
            return sampled;
        }
        if (id == MIE)
            return reduce_peak ? sample_hg_phase(u.xy, dir, MIE_HG_G) : sample_klein_nishina_phase(u.xy, dir, MIE_KLEIN_NISHINA_E);
        return isotropic_cloud ? sample_sphere_uniform(u.xy) : sample_cloud_phase(u, dir, reduce_peak);
    }
};

// Spectral Beer transmittance on the shadow ray. The column table stores
// integrated densities only. No sky radiance or multiple scattering is baked in.
public Spectrum air_transmittance(float3 pos, float3 dir, PathAir media)
{
    ColumnDensity column = ColumnDensity(column_density_lut, pos, dir);
    Spectrum result;
    [ForceUnroll]
    for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
        result[k] = column.transmittance(media.rmo.extinction[k]);
    return result;
}
