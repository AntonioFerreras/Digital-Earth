// The billows that displace the surface of a cloud's spheres
// (src/render/clouds/Billows.zig), read where a march needs them with no voxels: a
// cloud is the union of its spheres, each with its surface displaced apart by the
// billows' scales, coarsest first. A scale pushes the surface the scales before left
// along its normal by the scale's shift there; a point reads its distance to the
// pushed surface as that to a point the surface holds, straight under it or, by the
// scale's slope, where a plane of that slope would come nearest. Such a distance is
// never short of the surface's own, so a scale moves the surface by its amplitude at
// most, and a point farther from a surface than the amplitudes left to come is
// settled without reading them.
//
// The noise is src/assets/BillowTables.zig's two tables, which every cloud reads from
// a place of its own; lengths are in a cloud's recipe units.

module sphere_billows;

import common.constants;
import shared.bindings;
import shared.uniforms;

public ConstantBuffer<BillowUniforms> billow_scales;
// Per texel the gradient noise's slope, per lattice cell, in xyz and its value in w.
public Texture3D<float4> billow_gradient;
// Per texel from the nearest feature point to the texel in xyz and that distance's
// square in w.
public Texture3D<float4> billow_features;

public static const uint BILLOWS_MAX = 3;
static const float FLOAT_MIN = 1.175494351e-38;
static const float FLOAT_EPSILON = 1.192092896e-7;

// A table's period in lattice cells, and its texels per axis: a period's and the first
// again.
static const float TABLE_PERIOD = 16.0;
static const float TABLE_TEXELS = 129.0;

float4 table_read(Texture3D<float4> table, float3 point)
{
    float3 x = frac(point / TABLE_PERIOD) * (TABLE_TEXELS - 1.0);
    return table.SampleLevel(linear_clamp, (x + 0.5) / TABLE_TEXELS, 0.0);
}

// Where a reading of seed `seed` starts in a table, in lattice cells.
float3 table_offset(uint seed)
{
    return TABLE_PERIOD * float3(seed * uint3(2654435761u, 2246822519u, 3266489917u)) / 4294967296.0;
}

// Rounded puffs with sharp creases between them, of `size`, at `point`: the value in
// w and its slope in xyz. Folded gradient noise over three octaves, half blended with
// rounded cells: the fold and the cells' profile are worked here, so the tables hold
// smooth things alone.
float4 billows(float3 point, float size, uint seed)
{
    const uint octave_count = 3;
    const float octave_gain = 0.45;
    const float fold_gain = 2.4;
    const float cell_blend = 0.5;
    const float cell_frequency = 1.3;
    const uint cell_seed = 101;
    const uint octave_seed = 7;
    const float bump_extent = 0.6;
    // Its slope's divisor at least: the profile is upright at a bump's rim.
    const float profile_min = 1e-6;
    float4 sum = 0.0;
    float total = 0.0;
    float gain = 1.0;
    float frequency = 1.0 / size;
    for (uint octave = 0; octave < octave_count; octave++)
    {
        float4 noise = table_read(billow_gradient, point * frequency + table_offset(seed + octave_seed * octave));
        float folded = abs(noise.w) * fold_gain;
        sum += folded < 1.0 ? gain * float4(sign(noise.w) * fold_gain * frequency * noise.xyz, folded) : float4(0.0, 0.0, 0.0, gain);
        total += gain;
        gain *= octave_gain;
        frequency *= 2.0;
    }
    float cell_scale = cell_frequency / size;
    float4 feature = table_read(billow_features, point * cell_scale + table_offset(seed + cell_seed));
    float inner = 1.0 - feature.w / bump_extent;
    float4 cells = 0.0;
    if (inner > 0.0)
    {
        float profile = sqrt(inner);
        cells = float4(-feature.xyz * cell_scale / (bump_extent * max(profile, profile_min)), profile);
    }
    return lerp(sum / total, cells, cell_blend);
}

// How far scale `scale` of a cloud of seed `seed` moves the surface out at `point`, in
// w, held between `held`'s two, and that shift's slope there, in xyz.
public float4 billow_shift(uint scale, uint seed, float3 point, float2 held)
{
    float amplitude = billow_scales.scales[scale].x;
    float4 noise = billows(point, billow_scales.scales[scale].y, seed + billow_scales.seed_steps[scale]);
    float stretch = 1.0 / (billow_scales.stretch.y - billow_scales.stretch.x);
    float normalized = (noise.w - billow_scales.stretch.x) * stretch;
    float moved = 2.0 * amplitude * (saturate(normalized) - billow_scales.stretch.z);
    bool free = normalized > 0.0 && normalized < 1.0 && moved > held.x && moved < held.y;
    return float4(free ? 2.0 * amplitude * stretch * noise.xyz : float3(0.0), clamp(moved, held.x, held.y));
}

// No hold on a shift.
public static const float2 UNHELD = float2(-FLOAT_MAX, FLOAT_MAX);

// How far the first `count` scales from `scale` on move a surface at most, together.
public float billow_reach(uint scale, uint count)
{
    float reach = 0.0;
    for (uint k = scale; k < min(count, BILLOWS_MAX); k++)
        reach += billow_scales.scales[k].x;
    return reach;
}

// What a point inside a cloud reads as its depth below a displaced surface is taken to
// be at most this many times the depth itself: 1.22 times was the most measured
// (docs/research/20261121-sphere-graph-light.md).
public static const float DISTANCE_SLACK = 1.25;

// In x, from `point` to the surface of `sphere` as the cloud's first `count` scales
// displace it, the coarsest held between `held`'s two there, negative inside, where
// the surface's density fades over `fade`: read only as far as it settles which side
// of the fade the point is on, and in y how far the scales not read may still move
// the surface.
public float2 displaced_distance(float3 point, float4 sphere, uint seed, uint count, float fade, float2 held)
{
    float3 from_centre = point - sphere.xyz;
    float from_centre_length = length(from_centre);
    float distance = from_centre_length - sphere.w;
    float3 normal = from_centre / max(from_centre_length, FLOAT_MIN);
    float3 foot = point - distance * normal;
    for (uint k = 0; k < min(count, BILLOWS_MAX); k++)
    {
        // From the foot to the point is the surface's normal there, as the foot is the
        // surface's nearest; on the surface, the normal the scale before left.
        float3 out_dir = normalize((distance < 0.0 ? -1.0 : 1.0) * (point - foot) + FLOAT_EPSILON * normal);
        // The sphere's band holds the coarsest scale alone.
        float2 hold = k == 0 ? held : UNHELD;
        float4 shift = billow_shift(k, seed, foot, hold);
        float3 slope = shift.xyz - dot(shift.xyz, out_dir) * out_dir;
        // Over the pushed surface, along the normal.
        float height = distance - shift.w;
        float3 across = foot + height * slope / (1.0 + dot(slope, slope));
        across += billow_shift(k, seed, across, hold).w * out_dir;
        float3 under = foot + shift.w * out_dir;
        foot = dot(point - across, point - across) < dot(point - under, point - under) ? across : under;
        distance = (height < 0.0 ? -1.0 : 1.0) * length(point - foot);
        normal = normalize(out_dir - slope);
        // The scales left cannot bring the surface this far.
        float left = billow_reach(k + 1, count);
        if (abs(distance) > left + 0.5 * fade)
            return float2(distance, left);
    }
    return float2(distance, 0.0);
}

// The scales of a cloud's `count` that show where the surface fades over `fade`:
// those that move it by more than the fade from trough to crest.
public uint billows_shown(uint count, float fade)
{
    uint shown = 0;
    for (uint k = 0; k < min(count, BILLOWS_MAX); k++)
        shown += 2.0 * billow_scales.scales[k].x > fade ? 1 : 0;
    return shown;
}
