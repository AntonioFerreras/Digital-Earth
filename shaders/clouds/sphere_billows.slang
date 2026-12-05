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
// Per texel the rounded cells' profile, and those of cells half and a quarter as
// large, a channel each.
public Texture3D<float4> billow_detail;
// Per texel curl noise, the cross of two gradient noises' slopes, in xyz.
public Texture3D<float4> billow_flow;

public static const uint BILLOWS_MAX = 3;
static const float FLOAT_EPSILON = 1.192092896e-7;

// A table's period in lattice cells, and its texels per axis: a period's and the first
// again.
static const float TABLE_PERIOD = 16.0;
static const float TABLE_TEXELS = 129.0;
// The detail table's period in its coarsest octave's cells, and its octaves.
static const float DETAIL_PERIOD = 8.0;
static const uint DETAIL_OCTAVES = 3;
// What the gradient noise is multiplied by for its folds, past 1 a crease: the
// gradient table's values are about 1 / FOLD_GAIN at most.
static const float FOLD_GAIN = 2.4;

float4 table_read(Texture3D<float4> table, float3 point, float period)
{
    float3 x = frac(point / period) * (TABLE_TEXELS - 1.0);
    return table.SampleLevel(linear_clamp, (x + 0.5) / TABLE_TEXELS, 0.0);
}

// Where a reading of seed `seed` starts in a table, in lattice cells.
float3 table_offset(uint seed)
{
    return TABLE_PERIOD * float3(seed * uint3(2654435761u, 2246822519u, 3266489917u)) / 4294967296.0;
}

// A billow's noise of `size` at `point`: the value in w and its slope in xyz. Rounded
// cells, a ball's profile about each feature point with a crease where two meet, by
// `billow_scales.noise.x`'s share; the rest gradient noise folded about zero over
// three octaves, whose creases wander across them. The fold and the cells' profile
// are worked here, so the tables hold smooth things alone. Where
// `billow_scales.seed_steps.w`, the distorted fractal stands in the folds' place:
// the octaves unfolded, the coarsest's cells as large as the rounded cells and each
// `billow_scales.reads.y` as strong as the one before, each read as far uphill of
// the ones before as
// `billow_scales.reads.x` of their slopes, in their own cells, which spreads the
// high ground into rounded patches and squeezes the low to creases; its slope is
// the octaves' own, as if they stood where they were read. Where `detailed`, the
// cells are the detail table's: these and those half and a quarter as large as one,
// with no slope, where the surface fades over `fade`.
float4 billows(float3 point, float size, uint seed, bool detailed, float fade)
{
    const uint octave_count = 3;
    const float octave_gain = 0.45;
    const float cell_frequency = 1.3;
    const uint cell_seed = 101;
    const uint octave_seed = 7;
    const uint fractal_seed = 401;
    const float bump_extent = 0.6;
    // Its slope's divisor at least: the profile is upright at a bump's rim.
    const float profile_min = 1e-6;
    float cell_share = billow_scales.noise.x;
    float4 folds = 0.0;
    if (cell_share < 1.0 && billow_scales.seed_steps.w != 0)
    {
        float total = 0.0;
        float gain = 1.0;
        float frequency = cell_frequency / size;
        float3 uphill = 0.0;
        for (uint octave = 0; octave < octave_count; octave++)
        {
            float4 noise = table_read(billow_gradient, (point + uphill) * frequency + table_offset(seed + fractal_seed + octave_seed * octave), TABLE_PERIOD);
            folds += gain * float4(frequency * noise.xyz, noise.w);
            uphill += billow_scales.reads.x * gain * noise.xyz / frequency;
            total += gain;
            gain *= billow_scales.reads.y;
            frequency *= 2.0;
        }
        folds /= total;
    }
    else if (cell_share < 1.0)
    {
        float total = 0.0;
        float gain = 1.0;
        float frequency = 1.0 / size;
        for (uint octave = 0; octave < octave_count; octave++)
        {
            float4 noise = table_read(billow_gradient, point * frequency + table_offset(seed + octave_seed * octave), TABLE_PERIOD);
            float folded = abs(noise.w) * FOLD_GAIN;
            folds += folded < 1.0 ? gain * float4(sign(noise.w) * FOLD_GAIN * frequency * noise.xyz, folded) : float4(0.0, 0.0, 0.0, gain);
            total += gain;
            gain *= octave_gain;
            frequency *= 2.0;
        }
        folds /= total;
    }
    float cell_scale = cell_frequency / size;
    float3 at = point * cell_scale + table_offset(seed + cell_seed);
    float4 cells = 0.0;
    if (detailed)
    {
        float4 octaves = table_read(billow_detail, at, DETAIL_PERIOD);
        float sum = 0.0;
        float total = 0.0;
        float gain = 1.0;
        for (uint k = 0; k < DETAIL_OCTAVES; k++)
        {
            // A bump and the crease beside it are one period, which a grid holds from
            // two voxels to it and whole from four; an octave it does not hold reads
            // as its mean.
            float voxels = 1.0 / (fade * cell_scale * float(1u << k));
            float resolved = k == 0 || fade <= 0.0 ? 1.0 : saturate(0.5 * voxels - 1.0);
            sum += gain * lerp(billow_scales.detail_means[k], octaves[k], resolved);
            total += gain;
            gain *= billow_scales.detail.w;
        }
        cells.w = sum / total;
    }
    else
    {
        float4 feature = table_read(billow_features, at, TABLE_PERIOD);
        float inner = 1.0 - feature.w / bump_extent;
        if (inner > 0.0)
        {
            float profile = sqrt(inner);
            cells = float4(-feature.xyz * cell_scale / (bump_extent * max(profile, profile_min)), profile);
        }
    }
    return lerp(folds, cells, cell_share);
}

// The mean of scale `scale`'s stretched noise, which its shift is taken about.
float billow_mean(uint scale)
{
    return scale + 1 == BILLOWS_MAX && billow_scales.detail.w > 0.0 ? billow_scales.detail.z : billow_scales.stretch.z;
}

// What a sphere whose billows are `unit` bench units in size has its billows' depth
// multiplied by: the less, the larger it is, as the power of minus
// `billow_scales.reads.w` of its size in `billow_scales.reads.z`'s.
public float billow_deepening(float unit)
{
    return pow(unit / billow_scales.reads.z, -billow_scales.reads.w);
}

// How high scale `scale`'s shift of `moved`, leaning out by `lean`, `deep` times as
// deep, stands from its trough, 0, to its crest, 1.
float billow_height(uint scale, float moved, float lean, float deep)
{
    return saturate(0.5 * (moved / (deep * billow_scales.scales[scale].x) - lean) + billow_mean(scale));
}

// How far scale `scale` of a cloud of seed `seed` moves the surface out at `point`, in
// w, held between `held`'s two, and that shift's slope there, in xyz: about none on
// the whole, or out by `lean`'s share of the amplitude. The finest scale has its finer
// octaves folded in where `billow_scales.detail` gives them a depth, as far as a
// surface that fades over `fade` holds them; `deep` times as deep.
public float4 billow_shift(uint scale, uint seed, float3 point, float2 held, float lean, float fade, float deep)
{
    float amplitude = deep * billow_scales.scales[scale].x;
    bool detailed = scale + 1 == BILLOWS_MAX && billow_scales.detail.w > 0.0;
    float3 stretched = detailed ? billow_scales.detail.xyz : billow_scales.stretch.xyz;
    float4 noise = billows(point, billow_scales.scales[scale].y, seed + billow_scales.seed_steps[scale], detailed, fade);
    float stretch = 1.0 / (stretched.y - stretched.x);
    float normalized = (noise.w - stretched.x) * stretch;
    float moved = 2.0 * amplitude * (saturate(normalized) - stretched.z) + lean * amplitude;
    bool free = normalized > 0.0 && normalized < 1.0 && moved > held.x && moved < held.y;
    return float4(free ? 2.0 * amplitude * stretch * noise.xyz : float3(0.0), clamp(moved, held.x, held.y));
}

// No hold on a shift.
public static const float2 UNHELD = float2(-FLOAT_MAX, FLOAT_MAX);


// How far the first `count` scales from `scale` on, leaning out by `lean`, `deep`
// times as deep, move a surface at most, together: in x in, in y out. A scale's
// shift is its stretched noise, from 0 to 1, about its mean, over twice its
// amplitude.
public float2 billow_reach(uint scale, uint count, float lean, float deep)
{
    float2 reach = 0.0;
    for (uint k = scale; k < min(count, BILLOWS_MAX); k++)
    {
        float mean = billow_mean(k);
        reach += billow_scales.scales[k].x * float2(max(2.0 * mean - lean, 0.0), 2.0 * (1.0 - mean) + lean);
    }
    return deep * reach;
}

// How far a cumulus base's wisps move its edge out at `point`, of a cloud of seed
// `seed` with `count` scales: at each scale gradient noise of its size, by its
// amplitude, `deep` times as deep.
public float wisp_shift(uint seed, float3 point, uint count, float deep)
{
    float shift = 0.0;
    for (uint k = 0; k < min(count, BILLOWS_MAX); k++)
    {
        float noise = table_read(billow_gradient, point / billow_scales.scales[k].y + table_offset(seed + billow_scales.seed_steps[k]), TABLE_PERIOD).w;
        shift += billow_scales.scales[k].x * clamp(FOLD_GAIN * noise, -1.0, 1.0);
    }
    return deep * shift;
}

// A flow that neither gathers nor spreads, at `point` in lattice cells, of seed
// `seed`: curl noise, of strength one on the whole.
public float3 curl_flow(float3 point, uint seed)
{
    const uint flow_seed = 211;
    return table_read(billow_flow, point + table_offset(flow_seed + seed), TABLE_PERIOD).xyz;
}

// How far the first `count` scales from `scale` on, `deep` times as deep, move a
// wisp's edge at most, either way: their amplitudes together.
public float wisp_reach(uint scale, uint count, float deep)
{
    float reach = 0.0;
    for (uint k = scale; k < min(count, BILLOWS_MAX); k++)
        reach += billow_scales.scales[k].x;
    return deep * reach;
}

// What a point inside a cloud reads as its depth below a displaced surface is taken to
// be at most this many times the depth itself: 1.22 times was the most measured
// (docs/research/20261121-sphere-graph-light.md).
public static const float DISTANCE_SLACK = 1.25;

// In x, from `point` to the surface of `sphere` as the cloud's first `count` scales
// displace it, leaning out by `lean`, the coarsest held between `held`'s two there,
// negative inside, where the surface's density fades over `fade`: read only as far
// as it settles which side of the fade the point is on, and in y how far the scales
// not read may still move the surface.
//
// The surface is a height over the sphere, one for each way out of its centre, so
// that all of a cloud hangs together: a point is inside where it is lower than the
// surface over its foot on the sphere. A scale pushes the surface the scales before
// left along its normal, which leans downhill of them: over a foot stands what was
// pushed from uphill of it by the push times the slope, and stands as high as the
// push along a normal that much off the sphere's is. The distance is the height's
// to the plane of the surface's slope there. The billows are `deep` times as deep.
public float2 displaced_distance(float3 point, float4 sphere, uint seed, uint count, float fade, float2 held, float lean, float deep)
{
    float3 from_centre = point - sphere.xyz;
    float from_centre_length = length(from_centre);
    float height = from_centre_length - sphere.w;
    float3 normal = from_centre / max(from_centre_length, FLOAT_MIN);
    // On the surface so far, under the point.
    float3 foot = point - height * normal;
    // The surface's slope so far, across the sphere's normal.
    float3 slope = 0.0;
    // What a scale keeps of its shift: less by `billow_scales.noise.w` the further
    // down the sphere faces there, and by `billow_scales.noise.z` in the coarser
    // scales' troughs, all of it on their crests.
    float kept = lerp(1.0, saturate(1.0 + normal.y), billow_scales.noise.w);
    for (uint k = 0; k < min(count, BILLOWS_MAX); k++)
    {
        // The sphere's band holds the coarsest scale alone.
        float2 hold = k == 0 ? held : UNHELD;
        // The cosine of the surface's normal with the sphere's.
        float upright = rsqrt(1.0 + dot(slope, slope));
        // Read at the foot, then again where the slope moves the foot to: one call, so
        // the billows' code is inlined once.
        float3 at = foot;
        float4 whole;
        [loop]
        for (uint read = 0; read < 2; read++)
        {
            whole = billow_shift(k, seed, at, hold, lean, fade, deep);
            if (read == 1 || !(dot(slope, slope) > 0.0))
                break;
            at = foot + kept * upright * whole.w * slope;
        }
        float4 shift = kept * upright * whole;
        height -= shift.w;
        foot += shift.w * normal;
        slope += shift.xyz - dot(shift.xyz, normal) * normal;
        kept *= lerp(1.0, billow_height(k, whole.w, lean, deep), billow_scales.noise.z);
        // The scales left cannot bring the surface this far, either way.
        float2 reach = billow_reach(k + 1, count, lean, deep);
        float left = max(reach.x, reach.y);
        if (abs(height) > left + 0.5 * fade)
            return float2(height * rsqrt(1.0 + dot(slope, slope)), left);
    }
    return float2(height * rsqrt(1.0 + dot(slope, slope)), 0.0);
}

// The scales of a cloud's `count`, `deep` times as deep, that show where the surface
// fades over `fade`: those that move it by more than the fade from trough to crest.
public uint billows_shown(uint count, float fade, float deep)
{
    uint shown = 0;
    for (uint k = 0; k < min(count, BILLOWS_MAX); k++)
        shown += 2.0 * deep * billow_scales.scales[k].x > fade ? 1 : 0;
    return shown;
}
