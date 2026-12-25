// Geometry of a uniform solar disk above a spherical horizon.
// The cloud bench tabulates the integral. The path tracer samples it.
module solar_disk;

import common.constants;

public static const uint SOLAR_STRIPS = 16;

// Sine of the depression angle of the geometric horizon. Factor the
// difference of squares to retain precision close to sea level.
public float horizon_dip(float r)
{
    return sqrt(max(0.0, (r - PLANET_RADIUS) * (r + PLANET_RADIUS))) / r;
}

public struct SolarDisk
{
    public float visible_area;
    float centre;
    float half_span;
    float cut;

    public __init(float mu, float dip)
    {
        // Linearize the zenith cosine over the small angular radius.
        centre = mu;
        half_span = SUN_ANGULAR_RADIUS * sqrt(max(0.0, 1.0 - mu * mu));
        cut = clamp((-dip - mu) / max(half_span, 1e-8), -1.0, 1.0);
        visible_area = saturate(0.5 - (asin(cut) + cut * sqrt(max(0.0, 1.0 - cut * cut))) / PI);
    }

    // Midpoints over the clipped disk. Normalize the chord weights
    // separately so a thin crescent retains its exact area.
    public float strip(uint index, out float weight)
    {
        float y = lerp(cut, 1.0, (float(index) + 0.5) / float(SOLAR_STRIPS));
        weight = sqrt(max(0.0, 1.0 - y * y));
        return centre + y * half_span;
    }
};
