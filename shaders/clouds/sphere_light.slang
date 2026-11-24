// What the view's march reads of the sphere-graph light (clouds/sphere_graph.slang):
// the solve's fluence at a point, by the grid of sphere lists; the sun's optical depths
// there, by the map of them; the sun's correction, by its table; and the forward
// series.
//
// Importing this module declares their globals next to the solve's state's.

module sphere_light;

import atmosphere.phase;
import clouds.bench_volume;
import clouds.sphere_graph;
import common.constants;
import shared.bindings;
import shared.uniforms;

// Per cell of the grid, GRAPH_LIST_LENGTH spheres, nearest first, NO_SPHERE after the
// last: every sphere that holds a point of the cell, and the nearest to any.
public StructuredBuffer<uint> graph_lists;
// The optical depth from outside the clouds along the sun's light to each texel's
// centre, over the cube about the ball `graph.bounds`: x and y across the light by
// `sun_frame`, z along it.
public Texture3D<float> graph_sun_depths;
// The sun's correction over its four inputs, each on TABLE_NODES nodes: the transport
// depths towards the sun along x and past the point along y, the solve's value along
// z within a slab, and its slope from slab to slab.
public Texture3D<float> graph_sun_table;
// The forward series past its first term: along x the optical depth from the sun to
// the view, as the root of its share of SERIES_DEPTH_MAX, and along y the angle
// between the sun's light and the view's.
public Texture2D<float> graph_series;

public static const uint TABLE_NODES = 24;
// A point outside every sphere reads the nearest one's light this far in from
// its surface, in radii.
static const float SNAP_RADIUS = 0.995;


uint list_first(float3 pos)
{
    uint3 cells = graph.grid_cells.xyz;
    uint3 cell = uint3(clamp((pos - graph.grid_origin.xyz) / graph.grid_origin.w, 0.0, float3(cells - 1)));
    return GRAPH_LIST_LENGTH * (cell.x + cells.x * (cell.y + cells.y * cell.z));
}

// Sphere `index`'s fluence at `pos`, a point it holds, and its derivative along each
// axis: its cells' fields blended, every cell whose site is within two transport mean
// free paths as far as the nearest's, which is one from the plane between them, by
// the square of what is left of that path. Zero where the sphere has no cell.
float4 sphere_fluence(uint index, float3 pos, float transport, out float4 gradient[3])
{
    for (uint axis = 0; axis < 3; axis++)
        gradient[axis] = 0.0;
    uint4 cells = graph_sphere_cells[index];
    float nearest = FLOAT_MAX;
    for (uint cell = cells.x; cell < cells.x + cells.y; cell++)
    {
        float4 placed = graph_cells[GRAPH_CELL_STATICS * cell + CELL_SITE];
        if (placed.w > 0.0)
            nearest = min(nearest, distance(pos, placed.xyz));
    }
    float4 fluence = 0.0;
    float weights = 0.0;
    for (uint cell = cells.x; cell < cells.x + cells.y; cell++)
    {
        float4 placed = graph_cells[GRAPH_CELL_STATICS * cell + CELL_SITE];
        float weight = 1.0 - 0.5 * (distance(pos, placed.xyz) - nearest) * transport;
        if (!(placed.w > 0.0) || weight <= 0.0)
            continue;
        weight *= weight;
        float4 cell_gradient[3];
        fluence += weight * CellField(cell).at(pos, cell_gradient);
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

// The solve's fluence at `pos`, and its derivative along each axis, both blended over
// the spheres that hold `pos` by (1 - rho^2 / r^2)^2 of its distance rho from each
// centre: the slopes blend, as the blend's own slope is not the field's. Two spheres'
// fields differ where their surfaces meet, and there that blend steps from one to the
// other. With CLOUD_BENCH_GRAPH_BLEND_ACROSS every sphere counts whose surface lies
// within a transport mean free path of the deepest one's, by the square of what is
// left of that path, each read at `pos` or at its surface where `pos` is outside it:
// the diffusion's fluence varies no faster.
public float4 graph_fluence(float3 pos, float transport, out float4 gradient[3])
{
    for (uint axis = 0; axis < 3; axis++)
        gradient[axis] = 0.0;
    uint first = list_first(pos);
    bool held = false;
    float least_gap = FLOAT_MAX;
    float4 nearest = 0.0;
    for (uint slot = 0; slot < GRAPH_LIST_LENGTH; slot++)
    {
        uint index = graph_lists[first + slot];
        if (index == NO_SPHERE)
            break;
        float4 sphere = graph_spheres[index];
        float gap = distance(pos, sphere.xyz) - sphere.w;
        held = held || gap < 0.0;
        if (gap < least_gap)
        {
            least_gap = gap;
            nearest = sphere;
        }
    }
    if (least_gap == FLOAT_MAX)
        return 0.0;
    bool across = (bench.options.z & CLOUD_BENCH_GRAPH_BLEND_ACROSS) != 0;
    if (!held && !across)
    {
        // A sphere left out of the solve, or the surface's displacement, holds it.
        pos = nearest.xyz + SNAP_RADIUS * nearest.w * normalize(pos - nearest.xyz);
        first = list_first(pos);
    }
    float4 fluence = 0.0;
    float weights = 0.0;
    for (uint slot = 0; slot < GRAPH_LIST_LENGTH; slot++)
    {
        uint index = graph_lists[first + slot];
        if (index == NO_SPHERE)
            break;
        float4 sphere = graph_spheres[index];
        float3 d = pos - sphere.xyz;
        float3 at = pos;
        float weight;
        if (across)
        {
            float rho = length(d);
            weight = 1.0 - (rho - sphere.w - least_gap) * transport;
            if (rho > SNAP_RADIUS * sphere.w)
                at = sphere.xyz + SNAP_RADIUS * sphere.w * d / rho;
        }
        else
            weight = 1.0 - dot(d, d) / (sphere.w * sphere.w);
        if (weight <= 0.0)
            continue;
        weight *= weight;
        float4 sphere_gradient[3];
        fluence += weight * sphere_fluence(index, at, transport, sphere_gradient);
        for (uint axis = 0; axis < 3; axis++)
            gradient[axis] += weight * sphere_gradient[axis];
        weights += weight;
    }
    if (!(weights > 0.0))
        return 0.0;
    for (uint axis = 0; axis < 3; axis++)
        gradient[axis] /= weights;
    return fluence / weights;
}

// Where `graph_sun_depths` holds `pos`: the texture coordinate.
public float3 sun_depths_coordinate(float3 pos, float3 sun, float3 across, float3 across2)
{
    float3 r = (pos - graph.bounds.xyz) / (2.0 * graph.bounds.w);
    return float3(dot(r, across), dot(r, across2), -dot(r, sun)) + 0.5;
}

// The optical depths from `pos` towards the sun, x, and on past it along the sun's
// light, y.
public float2 sun_depths(float3 coordinate)
{
    float towards = graph_sun_depths.SampleLevel(linear_clamp, coordinate, 0.0);
    float last = 1.0 - 0.5 / float(graph.counts.z);
    float through = graph_sun_depths.SampleLevel(linear_clamp, float3(coordinate.xy, last), 0.0);
    return float2(towards, max(through - towards, 0.0));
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
