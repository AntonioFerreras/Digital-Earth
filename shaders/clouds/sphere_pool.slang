// The clouds' spheres as each frame makes them (src/render/clouds/Spheres.zig): every
// cloud's block of the pool (clouds/cloud_record.slang), how many spheres each grew,
// and per sphere a table of how much cloud the sun's light crossed before reaching
// it, which modes/cloud_spheres.slang's kernels fill.

module sphere_pool;

import clouds.cloud_record;
import shared.uniforms;

public ConstantBuffer<SpherePoolUniforms> pool;
public StructuredBuffer<CloudRecord> cloud_records;
// Bench frame and units.
public StructuredBuffer<float4> cloud_spheres;
public StructuredBuffer<uint> cloud_sizes;
// Per sphere, where its surface may lie once its cloud's billows displace it, as
// distances out from its own surface in bench units: x the least and y the most. A
// point nearer the centre than the least is inside the cloud whatever the billows
// do, and none of the sphere reaches a point past the most.
public StructuredBuffer<float2> sphere_bands;
// Per sphere, a square of lines towards the sun over the sphere's disc as the sun sees
// it, `pool.counts.y` a side, row by row: the length of cloud along each line past
// where it leaves the sphere, or past the plane through the centre for a line that
// misses it.
public StructuredBuffer<float> sun_tables;

// Whether the pool's place `index` holds a sphere.
public bool sphere_grown(uint index)
{
    uint cloud = index / CLOUD_SPHERES_MAX;
    return cloud < pool.counts.x && index % CLOUD_SPHERES_MAX < cloud_sizes[cloud];
}

// The frame the sun's lines are laid out in: across, up, and towards the sun.
public struct SunFrame
{
    public float3 right;
    public float3 up;
    public float3 sun;

    public __init(float3 towards_sun)
    {
        sun = towards_sun;
        float3 h = abs(sun.y) > 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        right = normalize(cross(sun, h));
        up = cross(sun, right);
    }

    // Where `rel`, from a sphere's centre, lies across the lines.
    public float2 across(float3 rel)
    {
        return float2(dot(rel, right), dot(rel, up));
    }
};

// How far along the line from `pos` towards the sun the sphere reaches, were its
// surface `lift` farther out than it is: negative where the line has left it before
// `pos`, by how far.
public float sun_inside(float4 sphere, float3 pos, SunFrame frame, float lift)
{
    float3 rel = pos - sphere.xyz;
    float2 across = frame.across(rel);
    float radius = max(sphere.w + lift, 0.0);
    return sqrt(max(radius * radius - dot(across, across), 0.0)) - dot(rel, frame.sun);
}

// The length of cloud between `pos` and the sun, by the sphere at `index`, which holds
// `pos` or nearly: in x the rest of the sphere along the line, exactly, negative
// where `pos` lies past the sphere, and in y, past where the line leaves the sphere,
// what the sphere's table holds for the lines about `pos`.
public float2 sun_chord(uint index, float4 sphere, float3 pos, SunFrame frame)
{
    float3 rel = pos - sphere.xyz;
    float2 across = frame.across(rel);
    float inside = sun_inside(sphere, pos, frame, 0.0);
    uint side = pool.counts.y;
    float2 texel = clamp((0.5 * across / sphere.w + 0.5) * float(side) - 0.5, 0.0, float(side - 1));
    uint2 low = min(uint2(texel), side - 2);
    float2 blend = texel - float2(low);
    uint first = index * side * side + low.y * side + low.x;
    float near = lerp(sun_tables[first], sun_tables[first + 1], blend.x);
    float far = lerp(sun_tables[first + side], sun_tables[first + side + 1], blend.x);
    return float2(inside, lerp(near, far, blend.y));
}
