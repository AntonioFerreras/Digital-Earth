// The procedural clouds' density from their spheres and billows alone, with no voxels:
// src/assets/ProceduralCloud.zig's `Noise.remeasured` and its `Noise.eroded`, which that
// file also bakes into the volumes the bench's reference reads, so that the two are one
// cloud. The billows' noise is src/assets/BillowTables.zig's, a few fetches a reading,
// or for an eroded cloud src/assets/ErosionTables.zig's, the scales' sum in two fetches.
//
// A cloud is the union of its spheres, each with its surface displaced apart by the
// billows' scales, coarsest first. A scale pushes the surface the scales before left
// along its normal by the scale's shift there; a point reads its distance to the
// pushed surface as that to a point the surface holds, straight under it or, by the
// scale's slope, where a plane of that slope would come nearest. Such a distance is
// never short of the surface's own, so a scale moves the surface by its amplitude at
// most, and a point farther from a surface than the amplitudes left to come is settled
// without reading them: most of a march's steps read one scale or none.
//
// Everything of a cloud is in its recipe frame, the generator's, which `Cloud` takes
// the bench frame's points and directions to.

module sphere_density;

import clouds.bench_volume;
import clouds.sphere_graph;
import common.constants;
import common.geometry;
import shared.bindings;

// Per cloud, CLOUD_VALUES. xyz where its recipe frame's origin lies in the bench frame
// and w the recipe units a bench unit is; the cosine and sine of its turn, and in zw's
// bits its first sphere in `graph_cloud_spheres` and their count; in x's bits how many
// scales its billows have and in y the distance over which its surface's density
// falls from one to none, and in z the most ErosionTables' two move its surface, none
// where it is not eroded; xyz the minimum corner of its grid of sphere lists and w a
// cell's edge's inverse; in xyz's bits the grid's cells per axis and in w's its first
// cell in `graph_cloud_cells`; then per scale two: the amplitude, the billows' size and
// the noise's stretch from x to y, and the noise's mean and in y's bits its seed. An
// eroded cloud has no scales, and there instead xyz where it reads the erosion's tables
// from, past a point, and w the coarse one's period; then x the detail's period and y
// the most the detail moves the surface.
public StructuredBuffer<float4> graph_clouds;
// Every cloud's spheres in its recipe frame, two each: xyz the centre and w the radius;
// then, as distances from its surface, outward positive, x the least and y the most at
// which the cloud's own surface may lie, and z the least and w the most the coarsest
// scale's shift is held to there.
public StructuredBuffer<float4> graph_cloud_spheres;
// Per cell of a cloud's grid, two: where its list starts in `graph_cloud_lists` and how
// many of the cloud's spheres it holds, those whose surfaces may come within a cell's
// edge of the cell, the deepest about its centre first; or a sphere that holds the cell
// past all its billows can take from it, and CELL_FULL.
public StructuredBuffer<uint> graph_cloud_cells;
public StructuredBuffer<uint> graph_cloud_lists;

static const uint CLOUD_VALUES = 11;
static const uint CLOUD_GRID = 3;
static const uint CLOUD_BILLOWS = 5;
static const uint CELL_FULL = 0xffffffff;
static const uint BILLOWS_MAX = 3;
static const float FLOAT_MIN = 1.175494351e-38;
static const float FLOAT_EPSILON = 1.192092896e-7;

// src/assets/BillowTables.zig's two, read between their texels' centres: per texel of
// `graph_noise` the gradient noise's slope, per lattice cell, in xyz and its value in w;
// of `graph_features` from the nearest feature point to the texel in xyz and that
// distance's square in w.
public Texture3D<float4> graph_noise;
public Texture3D<float4> graph_features;

// src/assets/ErosionTables.zig's two, read as those are: per texel how far out the
// coarsest scale of the billows moves the surface, and how far the finer scales do.
public Texture3D<float> graph_erosion_coarse;
public Texture3D<float> graph_erosion_detail;

// A table's period in lattice cells, and its texels per axis: a period's and the first
// again.
static const float TABLE_PERIOD = 16.0;
static const float TABLE_TEXELS = 129.0;

// An erosion table of `period` at `point`.
float erosion_read(Texture3D<float> table, float3 point, float period)
{
    float3 x = frac(point / period) * (TABLE_TEXELS - 1.0);
    return table.SampleLevel(linear_clamp, (x + 0.5) / TABLE_TEXELS, 0.0);
}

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
        float4 noise = table_read(graph_noise, point * frequency + table_offset(seed + octave_seed * octave));
        float folded = abs(noise.w) * fold_gain;
        sum += folded < 1.0 ? gain * float4(sign(noise.w) * fold_gain * frequency * noise.xyz, folded) : float4(0.0, 0.0, 0.0, gain);
        total += gain;
        gain *= octave_gain;
        frequency *= 2.0;
    }
    float cell_scale = cell_frequency / size;
    float4 feature = table_read(graph_features, point * cell_scale + table_offset(seed + cell_seed));
    float inner = 1.0 - feature.w / bump_extent;
    float4 cells = 0.0;
    if (inner > 0.0)
    {
        float profile = sqrt(inner);
        cells = float4(-feature.xyz * cell_scale / (bump_extent * max(profile, profile_min)), profile);
    }
    return lerp(sum / total, cells, cell_blend);
}

// A scale of a cloud's billows.
struct Billow
{
    float amplitude;
    float size;
    // The noise's values that stretch to 0 and 1, and its mean after that.
    float low;
    float high;
    float mean;
    uint seed;

    // How far out the scale moves the surface at `point`, in w, and that shift's slope
    // there, in xyz: held between `held`'s two.
    float4 shift(float3 point, float2 held)
    {
        float4 noise = billows(point, size, seed);
        float stretch = 1.0 / (high - low);
        float normalized = (noise.w - low) * stretch;
        float moved = 2.0 * amplitude * (saturate(normalized) - mean);
        held = float2(max(held.x, -amplitude), min(held.y, amplitude));
        bool free = normalized > 0.0 && normalized < 1.0 && moved > held.x && moved < held.y;
        return float4(free ? 2.0 * amplitude * stretch * noise.xyz : float3(0.0), clamp(moved, held.x, held.y));
    }
};

// A procedural cloud as its spheres and billows.
public struct Cloud
{
    float3 origin;
    // Recipe units a bench unit.
    public float inverse_length;
    float2 turn;
    uint first;
    uint count;
    uint billow_count;
    // The distance over which the density falls from one to none across the surface.
    float coverage;
    // Of an eroded cloud: the most the erosion's tables move the surface, and the detail
    // alone; where the cloud reads them from, past a point; and their periods.
    float erosion;
    float erosion_detail;
    float3 erosion_offset;
    float2 erosion_periods;
    float3 grid_low;
    float grid_inverse_edge;
    uint3 grid_size;
    uint grid_first;
    Billow scales[BILLOWS_MAX];
    // The amplitudes from each scale on, summed: how far the surface may yet move.
    float reach[BILLOWS_MAX + 1];

    public __init(uint index)
    {
        float4 placed = graph_clouds[CLOUD_VALUES * index];
        origin = placed.xyz;
        inverse_length = placed.w;
        float4 turned_spheres = graph_clouds[CLOUD_VALUES * index + 1];
        turn = turned_spheres.xy;
        first = asuint(turned_spheres.z);
        count = asuint(turned_spheres.w);
        float4 surface = graph_clouds[CLOUD_VALUES * index + 2];
        billow_count = asuint(surface.x);
        coverage = surface.y;
        erosion = surface.z;
        float4 eroded = graph_clouds[CLOUD_VALUES * index + CLOUD_BILLOWS];
        float4 detail = graph_clouds[CLOUD_VALUES * index + CLOUD_BILLOWS + 1];
        erosion_offset = eroded.xyz;
        erosion_periods = float2(eroded.w, detail.x);
        erosion_detail = detail.y;
        float4 grid = graph_clouds[CLOUD_VALUES * index + CLOUD_GRID];
        grid_low = grid.xyz;
        grid_inverse_edge = grid.w;
        float4 cells = graph_clouds[CLOUD_VALUES * index + CLOUD_GRID + 1];
        grid_size = asuint(cells.xyz);
        grid_first = asuint(cells.w);
        reach[BILLOWS_MAX] = 0.0;
        for (int k = BILLOWS_MAX - 1; k >= 0; k--)
        {
            float4 a = graph_clouds[CLOUD_VALUES * index + CLOUD_BILLOWS + 2 * k];
            float4 b = graph_clouds[CLOUD_VALUES * index + CLOUD_BILLOWS + 2 * k + 1];
            scales[k].amplitude = a.x;
            scales[k].size = a.y;
            scales[k].low = a.z;
            scales[k].high = a.w;
            scales[k].mean = b.x;
            scales[k].seed = asuint(b.y);
            reach[k] = reach[k + 1] + (uint(k) < billow_count ? a.x : 0.0);
        }
    }

    public float3 to_recipe(float3 pos)
    {
        float3 d = pos - origin;
        return inverse_length * float3(turn.x * d.x - turn.y * d.z, d.y, turn.y * d.x + turn.x * d.z);
    }

    public float3 direction(float3 dir)
    {
        return float3(turn.x * dir.x - turn.y * dir.z, dir.y, turn.y * dir.x + turn.x * dir.z);
    }

    // Sphere `index` of the cloud's, and where the cloud's surface may lie about it.
    public float4 sphere_at(uint index)
    {
        return graph_cloud_spheres[2 * (first + index)];
    }

    public float4 band_at(uint index)
    {
        return graph_cloud_spheres[2 * (first + index) + 1];
    }

    // Where the ray enters and leaves the grid's box, in the recipe frame; entry >= exit
    // for a miss.
    public float2 box_range(float3 point, float3 dir)
    {
        float3 inverse = safe_inverse(dir);
        float3 t0 = (grid_low - point) * inverse;
        float3 t1 = (grid_low + float3(grid_size) / grid_inverse_edge - point) * inverse;
        float3 near = min(t0, t1);
        float3 far = max(t0, t1);
        return float2(max(max(near.x, near.y), near.z), min(min(far.x, far.y), far.z));
    }

    public uint sphere_count()
    {
        return count;
    }

    // In x the density at `point` of the recipe frame, one inside and none outside,
    // and in y a distance within which it is the same everywhere: the cloud's surface
    // keeps to each sphere's band, and that distance is what the spheres alone give,
    // with no billow read.
    public float2 density(float3 point)
    {
        int3 cell = int3(floor((point - grid_low) * grid_inverse_edge));
        if (any(cell < 0) || any(cell >= int3(grid_size)))
        {
            // No sphere's surface leaves the grid's box.
            float3 to_box = max(max(grid_low - point, point - (grid_low + float3(grid_size) / grid_inverse_edge)), 0.0);
            return float2(0.0, length(to_box));
        }
        uint listed = 2 * (grid_first + uint(cell.x) + grid_size.x * (uint(cell.y) + grid_size.y * uint(cell.z)));
        uint list_first = graph_cloud_cells[listed];
        uint list_count = graph_cloud_cells[listed + 1];
        if (list_count == CELL_FULL)
        {
            float4 holder = sphere_at(list_first);
            return float2(1.0, band_at(list_first).x - (distance(point, holder.xyz) - holder.w));
        }
        // A sphere that holds the point past all its billows can take settles it,
        // before any of the billows is read.
        for (uint i = 0; i < list_count; i++)
        {
            uint index = graph_cloud_lists[list_first + i];
            float4 sphere = sphere_at(index);
            float depth = band_at(index).x - (distance(point, sphere.xyz) - sphere.w);
            if (depth > 0.0)
                return float2(1.0, depth);
        }
        float nearest = FLOAT_MAX;
        // A sphere the cell does not list is farther than a cell's edge past its bound.
        float clear = 1.0 / grid_inverse_edge;
        for (uint i = 0; i < list_count; i++)
        {
            uint index = graph_cloud_lists[list_first + i];
            float4 sphere = sphere_at(index);
            float4 band = band_at(index);
            float3 from_centre = point - sphere.xyz;
            float from_centre_length = length(from_centre);
            float distance = from_centre_length - sphere.w;
            clear = min(clear, max(distance - band.y, 0.0));
            if (distance > band.y)
                continue;
            float3 normal = from_centre / max(from_centre_length, FLOAT_MIN);
            float3 foot = point - distance * normal;
            for (uint k = 0; k < billow_count; k++)
            {
                // From the foot to the point is the surface's normal there, as the foot
                // is the surface's nearest; on the surface, the normal the scale before
                // left.
                float3 out_dir = normalize((distance < 0.0 ? -1.0 : 1.0) * (point - foot) + FLOAT_EPSILON * normal);
                // The sphere's band holds the coarsest scale alone.
                float2 held = k == 0 ? band.zw : float2(-FLOAT_MAX, FLOAT_MAX);
                float4 shift = scales[k].shift(foot, held);
                float3 slope = shift.xyz - dot(shift.xyz, out_dir) * out_dir;
                // Over the pushed surface, along the normal.
                float height = distance - shift.w;
                float3 across = foot + height * slope / (1.0 + dot(slope, slope));
                across += scales[k].shift(across, held).w * out_dir;
                float3 under = foot + shift.w * out_dir;
                foot = dot(point - across, point - across) < dot(point - under, point - under) ? across : under;
                distance = (height < 0.0 ? -1.0 : 1.0) * length(point - foot);
                normal = normalize(out_dir - slope);
                // The scales left cannot bring the surface this far.
                float left = reach[k + 1] + 0.5 * coverage;
                if (distance > left)
                    break;
                if (distance < -left)
                    return float2(1.0, 0.0);
            }
            nearest = min(nearest, distance);
        }
        if (erosion > 0.0 && nearest < FLOAT_MAX)
        {
            float3 read_at = point + erosion_offset;
            nearest -= erosion_read(graph_erosion_coarse, read_at, erosion_periods.x);
            // The detail cannot bring the surface farther than it reaches.
            if (abs(nearest) < erosion_detail + 0.5 * coverage)
                nearest -= erosion_read(graph_erosion_detail, read_at, erosion_periods.y);
        }
        float density = saturate(0.5 - nearest / coverage);
        return float2(density, density > 0.0 ? 0.0 : clear);
    }
};

// The density of the first `count` clouds at `pos` of the bench frame, summed. Each
// cloud is read anew: one kept across a march's steps goes through local memory.
public float clouds_density(float3 pos, uint count)
{
    float density = 0.0;
    for (uint index = 0; index < count; index++)
    {
        Cloud cloud = Cloud(index);
        density += cloud.density(cloud.to_recipe(pos)).x;
    }
    return density;
}

// In x that density and in y a distance within which it is the same everywhere, in the
// bench frame.
public float2 clouds_reading(float3 pos, uint count)
{
    float2 result = float2(0.0, FLOAT_MAX);
    for (uint index = 0; index < count; index++)
    {
        Cloud cloud = Cloud(index);
        float2 read = cloud.density(cloud.to_recipe(pos));
        result = float2(result.x + read.x, min(result.y, read.y / cloud.inverse_length));
    }
    return result;
}

// The next stretch of the ray past `reach` in which the first `count` clouds may have
// density: within a sphere's bound of it. x where it starts and y where it ends, in the
// bench frame; none where x is FLOAT_MAX.
public float2 clouds_span(float3 pos, float3 dir, float reach, uint count)
{
    float2 span = float2(FLOAT_MAX, 0.0);
    for (uint index = 0; index < count; index++)
    {
        Cloud cloud = Cloud(index);
        float3 from = cloud.to_recipe(pos);
        float3 along = cloud.direction(dir);
        for (uint i = 0; i < cloud.sphere_count(); i++)
        {
            float4 sphere = cloud.sphere_at(i);
            float2 hit = ray_sphere(from - sphere.xyz, along, sphere.w + cloud.band_at(i).y) / cloud.inverse_length;
            // A miss lies behind as well.
            if (hit.y <= reach)
                continue;
            float entry = max(hit.x, reach);
            if (entry < span.x || (entry == span.x && hit.y > span.y))
                span = float2(entry, hit.y);
        }
    }
    return span;
}

// The optical depth through the first `count` clouds along the ray, of `extinction` at
// unit density, or a value past `depth_max` once it exceeds it: each cloud's through
// its grid's box. Where the density is the same for a way, by `Cloud.density`, that way
// is taken at once; elsewhere by steps of at least `step`, read `offset` of their
// length along and as long as `march_steps` makes a cell's at the depth so far.
public float clouds_optical_depth(float3 pos, float3 dir, float extinction, float step, float depth_max, float offset, uint count)
{
    float depth = 0.0;
    for (uint index = 0; index < count && depth <= depth_max; index++)
    {
        Cloud cloud = Cloud(index);
        float3 from = cloud.to_recipe(pos);
        float3 along = cloud.direction(dir);
        float2 box = cloud.box_range(from, along);
        float t = max(box.x, 0.0);
        while (t < box.y && depth <= depth_max)
        {
            uint step_count;
            float dt;
            march_steps((box.y - t) / cloud.inverse_length, extinction, step, FLOAT_MAX, depth, 1.0, step_count, dt);
            dt *= cloud.inverse_length;
            float2 density = cloud.density(from + (t + offset * dt) * along);
            // The same from the point read on, and from where the step starts were it
            // read there; the step's own length at least.
            float covered = min(max(dt, offset * dt + density.y), box.y - t);
            depth += extinction * density.x * covered / cloud.inverse_length;
            t += covered;
        }
    }
    return depth;
}
