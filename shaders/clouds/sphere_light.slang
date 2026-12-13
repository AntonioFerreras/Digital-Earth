// What reads the sphere light's solve (clouds/sphere_graph.slang): the cells' numbers
// as the frame's sweeps left them, the fluence they give at a point, by the spheres'
// lists (clouds/sphere_lists.slang); the sun's correction, by its table; and the
// forward series.
//
// The diffusion misses what the strongly forward phase does near the lit surfaces,
// which a table of four dimensionless inputs, fitted once to path traced clouds,
// corrects for the sun; and fluence is not direction, so the light that reaches the
// view by a chain of near-forward scatters comes from a closed-form series on top of
// the isotropic share.

module sphere_light;

import atmosphere.phase;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.sphere_graph;
import clouds.sphere_lists;
import clouds.sphere_pool;
import common.constants;
import shared.bindings;
import shared.uniforms;

// Per sphere, RANGE_VALUES.
public StructuredBuffer<uint> graph_ranges;
// Per cell, GRAPH_CELL_VALUES.
public StructuredBuffer<float4> graph_cells;
// Per cell, GRAPH_UNKNOWNS: its numbers.
public StructuredBuffer<float4> graph_solution;
// The sun's correction over its four inputs, each on TABLE_NODES nodes: the transport
// depths towards the sun along x and past the point along y, the solve's value along
// z within a slab, and its slope from slab to slab.
public Texture3D<float> graph_sun_table;
// The forward series past its first term: along x the optical depth from the sun to
// the view, as the root of its share of SERIES_DEPTH_MAX, and along y the angle
// between the sun's light and the view's.
public Texture2D<float> graph_series;

public static const uint TABLE_NODES = 24;
public static const float SERIES_DEPTH_MAX = 90.0;
// A point outside a sphere reads its light this far in from its surface, in radii.
static const float SNAP_RADIUS = 0.995;
// In transport mean free paths: the depth below a free surface past which the
// diffusion's field holds, the length the diffusion resolves no finer than.
static const float SURFACE_LAYER = 1.0;

// A cell's light, as the last sweep left it.
struct CellField
{
    float3 site;
    // The value and the slope's x, y and z, each over the right-hand sides.
    float4 linear[GRAPH_LINEAR];
    // The sun's second order.
    float3 square;
    float3 mixed;

    __init(uint cell, float3 centre)
    {
        site = centre;
        for (uint row = 0; row < GRAPH_LINEAR; row++)
            linear[row] = graph_solution[GRAPH_UNKNOWNS * cell + row];
        square = graph_solution[GRAPH_UNKNOWNS * cell + UNKNOWN_SQUARE].xyz;
        mixed = graph_solution[GRAPH_UNKNOWNS * cell + UNKNOWN_MIXED].xyz;
    }

    // The fluence at `pos` and its derivative along each axis.
    float4 at(float3 pos, out float4 gradient[3])
    {
        float3 d = pos - site;
        float4 phi = linear[0] + d.x * linear[1] + d.y * linear[2] + d.z * linear[3];
        phi.x += dot(square, d * d) + dot(mixed, d * d.yzx);
        float3 bend = 2.0 * square * d + mixed * d.yzx + mixed.zxy * d.zxy;
        for (uint axis = 0; axis < 3; axis++)
            gradient[axis] = linear[1 + axis] + float4(bend[axis], 0.0, 0.0, 0.0);
        return phi;
    }
};

// Whole sphere `sphere`'s field `value` at `pos`, of slopes `gradient`, no lower than
// the diffusion allows within SURFACE_LAYER of its surface. With nothing arriving
// there, the surface condition phi = 2 D dphi/dz at depth z = 0, and neither
// absorption nor a negative source above, the fluence is concave in z and so lies above
// the line through the field's value SURFACE_LAYER in on the same radius that meets
// zero 2 D outside the surface. One field over a thick sphere lit through its faces
// falls through that line below the free surface it lights from inside.
float4 surface_floor(CellField field, float4 sphere, float3 pos, float transport, float4 value, inout float4 gradient[3])
{
    float3 offset = pos - sphere.xyz;
    float rho = length(offset);
    float layer = min(SURFACE_LAYER / transport, sphere.w);
    float depth = sphere.w - rho;
    if (depth >= layer || !(rho > 0.0))
        return value;
    float3 normal = offset / rho;
    float extrapolated = 2.0 / (3.0 * transport);
    float4 unused[3];
    float4 anchor = field.at(sphere.xyz + normal * (sphere.w - layer), unused);
    float4 line = anchor * (depth + extrapolated) / (layer + extrapolated);
    bool4 raised = line > value;
    for (uint axis = 0; axis < 3; axis++)
        gradient[axis] = select(raised, -anchor * normal[axis] / (layer + extrapolated), gradient[axis]);
    return select(raised, line, value);
}

// A cut sphere's cells, those of its range `cells` of the cut cells, x the first and y
// how many: the fluence at `pos` and its derivative along each axis, every cell with
// a volume counting whose site lies within two transport mean free paths of the
// nearest one's, by the square of what is left of that distance. Zero where none has
// a volume.
float4 cut_fluence(uint2 cells, float3 pos, float transport, out float4 gradient[3])
{
    for (uint axis = 0; axis < 3; axis++)
        gradient[axis] = 0.0;
    uint first = GRAPH_CELL_VALUES * (graph.capacities.z + cells.x) + CELL_SITE;
    float least = FLOAT_MAX;
    for (uint cut = 0; cut < cells.y; cut++)
    {
        float4 placed = graph_cells[first + GRAPH_CELL_VALUES * cut];
        if (placed.w > 0.0)
            least = min(least, distance(pos, placed.xyz));
    }
    float4 fluence = 0.0;
    float weights = 0.0;
    for (uint cut = 0; cut < cells.y; cut++)
    {
        float4 placed = graph_cells[first + GRAPH_CELL_VALUES * cut];
        float weight = 1.0 - 0.5 * (distance(pos, placed.xyz) - least) * transport;
        if (weight <= 0.0 || !(placed.w > 0.0))
            continue;
        weight *= weight;
        float4 cell_gradient[3];
        fluence += weight * CellField(graph.capacities.z + cells.x + cut, placed.xyz).at(pos, cell_gradient);
        for (uint axis = 0; axis < 3; axis++)
            gradient[axis] += weight * cell_gradient[axis];
        weights += weight;
    }
    if (!(weights > 0.0))
        return 0.0;
    for (uint axis = 0; axis < 3; axis++)
        gradient[axis] /= weights;
    return fluence / weights;
}

// The solve's fluence at `pos`, near cascade `near`, x the sun's per unit of its
// irradiance and yzw the sky's, and its derivative along each axis. Every solved
// sphere counts whose surface lies within a transport mean free path of the nearest
// one's, by the square of what is left of that path, each read at `pos` or at its
// surface where `pos` is outside it: the diffusion's fluence varies no faster, and two
// spheres' fields differ where their surfaces meet. The slopes blend, as the blend's
// own slope is not the field's. A cut sphere is read by `cut_fluence`; `whole` is the
// share of the blend that whole spheres give. A whole sphere is read by
// `surface_floor` where CLOUD_BENCH_SURFACE_FLOOR is set. The spheres are those the
// cells that hold `brick` of `cascade` list.
public float4 graph_fluence(float3 pos, uint cascade, uint3 brick, float transport, out float4 gradient[3], out float whole)
{
    for (uint axis = 0; axis < 3; axis++)
        gradient[axis] = 0.0;
    whole = 1.0;
    uint lists[LIST_LEVELS];
    float least_gap = FLOAT_MAX;
    for (uint level = 0; level < LIST_LEVELS; level++)
    {
        lists[level] = list_start(list_heads[list_cell(cascade, level, brick >> level)]);
        uint listed = list_spheres[lists[level]];
        for (uint k = 0; k < listed; k++)
        {
            uint index = list_spheres[lists[level] + 1 + k];
            float4 sphere = cloud_spheres[index];
            float gap = distance(pos, sphere.xyz) - sphere.w;
            if (gap < least_gap && graph_cells[GRAPH_CELL_VALUES * index + CELL_SITE].w > 0.0)
                least_gap = gap;
        }
    }
    if (least_gap == FLOAT_MAX)
        return 0.0;
    float4 fluence = 0.0;
    float weights = 0.0;
    float whole_weights = 0.0;
    bool floored = (bench.options.z & CLOUD_BENCH_SURFACE_FLOOR) != 0;
    for (uint level = 0; level < LIST_LEVELS; level++)
    {
        uint listed = list_spheres[lists[level]];
        for (uint k = 0; k < listed; k++)
        {
            uint index = list_spheres[lists[level] + 1 + k];
            float4 sphere = cloud_spheres[index];
            float3 d = pos - sphere.xyz;
            float rho = length(d);
            float weight = 1.0 - (rho - sphere.w - least_gap) * transport;
            if (weight <= 0.0 || !(graph_cells[GRAPH_CELL_VALUES * index + CELL_SITE].w > 0.0))
                continue;
            weight *= weight;
            float3 at = rho > SNAP_RADIUS * sphere.w ? sphere.xyz + SNAP_RADIUS * sphere.w * d / rho : pos;
            float4 sphere_gradient[3];
            uint2 cells = graph.reach.z > 0.0 ? uint2(graph_ranges[RANGE_VALUES * index + RANGE_CUT_FIRST], graph_ranges[RANGE_VALUES * index + RANGE_CUT_COUNT]) : 0;
            float4 read;
            if (cells.y > 0)
                read = cut_fluence(cells, at, transport, sphere_gradient);
            else
            {
                CellField field = CellField(index, sphere.xyz);
                read = field.at(at, sphere_gradient);
                if (floored)
                    read = surface_floor(field, sphere, at, transport, read, sphere_gradient);
            }
            fluence += weight * read;
            for (uint axis = 0; axis < 3; axis++)
                gradient[axis] += weight * sphere_gradient[axis];
            weights += weight;
            if (cells.y == 0)
                whole_weights += weight;
        }
    }
    for (uint axis = 0; axis < 3; axis++)
        gradient[axis] /= weights;
    whole = whole_weights / weights;
    return fluence / weights;
}

// `graph_fluence` at `pos` by the brick that holds it, found from `near`, a cascade
// taken to be near it.
public float4 graph_fluence(float3 pos, uint near, float transport, out float4 gradient[3], out float whole)
{
    uint cascade = cascade_of(pos, near);
    if (cascade >= bricks.size.y)
    {
        for (uint axis = 0; axis < 3; axis++)
            gradient[axis] = 0.0;
        whole = 1.0;
        return 0.0;
    }
    uint3 brick = min(uint3((pos - bricks.corners[cascade].xyz) / brick_edge(cascade)), bricks.extent.xyz - 1);
    return graph_fluence(pos, cascade, brick, transport, gradient, whole);
}

// The sun's fluence at a point with the table's correction, and the sky's: what the
// view scatters of the solve's `fluence` there, of slopes `gradient`, where the
// optical depths of cloud towards the sun along `sun` and on past the point are
// `depths`. The table corrects the share `tabled` of the fluence, the whole spheres'
// where CLOUD_BENCH_CUT_SKIPS_TABLE leaves the cut ones' alone.
public float4 corrected_fluence(float4 fluence, float4 gradient[3], float3 sun, float2 depths, float transport, float tabled)
{
    float share = 1.0 - cloud_phase_mean_cosine(true);
    float slope = -dot(float3(gradient[0].x, gradient[1].x, gradient[2].x), sun);
    fluence.x += tabled * sun_correction(share * depths.x, share * depths.y, fluence.x, slope / transport);
    return max(fluence, 0.0);
}

// What the diffusion misses of the sun's fluence, per unit irradiance, from the table
// (python/clouds/sphere_graph_table.py): by the transport depths towards the sun and
// on past the point, the solve's value there, and its slope along the sun's light per
// transport mean free path. Each input is squashed onto [0, 1] as the table's fit
// squashed it.
public float sun_correction(float depth_towards, float depth_past, float value, float slope)
{
    const float depth_scale = 3.0;
    const float value_max = 2.5;
    const float slope_scale = 0.6;
    float4 unit = float4(1.0 - exp(-depth_towards / depth_scale), 1.0 - exp(-depth_past / depth_scale),
                         saturate(value / value_max), 0.5 + 0.5 * tanh(slope / slope_scale));
    float4 node = unit * float(TABLE_NODES - 1);
    float slab = min(floor(node.w), float(TABLE_NODES - 2));
    // Between a slab's first and last texel centres the filter never leaves it.
    float3 texel = node.xyz + 0.5;
    float3 texels = float3(TABLE_NODES, TABLE_NODES, TABLE_NODES * TABLE_NODES);
    float lower = graph_sun_table.SampleLevel(linear_clamp, (texel + float3(0.0, 0.0, slab * float(TABLE_NODES))) / texels, 0.0);
    float upper = graph_sun_table.SampleLevel(linear_clamp, (texel + float3(0.0, 0.0, (slab + 1.0) * float(TABLE_NODES))) / texels, 0.0);
    return lerp(lower, upper, node.w - slab);
}

// The share of a chain's phase past its isotropic part, 1 minus its mean cosine: the
// part the fluence's isotropic scattering already carries.
public float isotropic_share(float mean_cosine)
{
    return (1.0 - mean_cosine) / (4.0 * PI);
}

// The sun's light that reaches the view along a chain of near-forward scatters, per
// unit irradiance and scattering coefficient, where the optical depth from the sun to
// the point and on to the view is `depth` and the cosine between the sun's light and
// the view's `cos_theta`: over the chain's k other scatters,
//
//     sum of Poisson(k; depth) / (k + 1) (phase of k + 1 scatters - its isotropic share).
//
// A chain's phase is the phases' convolution, whose Legendre moments are their
// products; any of its scatters could be the one at the point, hence the division.
// The first term, single scattering, is exact, by `forward_single` of the cosine; the
// rest is `graph_series`, read at `forward_angle` of it.
public float forward_series(float depth, float single, float angle)
{
    uint2 texels;
    graph_series.GetDimensions(texels.x, texels.y);
    float2 node = float2(sqrt(saturate(depth / SERIES_DEPTH_MAX)), angle) * float2(texels - 1);
    return exp(-depth) * single + graph_series.SampleLevel(linear_clamp, (node + 0.5) / float2(texels), 0.0);
}

public float forward_single(float cos_theta)
{
    return cloud_phase(cos_theta, false) - isotropic_share(cloud_phase_mean_cosine(false));
}

public float forward_angle(float cos_theta)
{
    return acos(clamp(cos_theta, -1.0, 1.0)) / PI;
}
