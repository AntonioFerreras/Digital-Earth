// The cloud bench's sphere-graph light (src/render/CloudBench.zig,
// docs/research/20261121-sphere-graph-light.md): all the light a cloud made of
// overlapping spheres scatters towards the view, solved by sweeps each frame
// (modes/cloud_bench_spheres.slang) and read at every step of the view's march.
//
// Light that has scattered often diffuses, in a medium rescaled so that a forward
// scatter counts as none: of the transport extinction sigma' = (1 - g) sigma, with the
// diffusion constant D = 1 / (3 sigma'). Each sphere owns the part of the cloud
// nearer to it than to any other by the power distance, in one cell or, where it is
// many transport mean free paths across, in several about sites inside it
// (modes/cloud_cells.slang). A cell carries, per right-hand side, a fluence
//
//     phi(x) = value + slope . d + d . second d,   d = x - site,
//
// `second` a symmetric matrix that only the sun's light has: its deposit falls off
// within a transport mean free path of the lit surface, which bends the fluence more
// than the sky's light does. The right-hand sides are the sun's, per unit of its
// irradiance, and the sky's in each colour channel. A cell's equations are the
// diffusion's weak form tested by each of its field's monomials, 1, x, y, z, x^2, y^2,
// z^2, xy, yz and zx of d: all ten for the sun, the first GRAPH_LINEAR for the sky.
// At a point the cells about it blend. The diffusion misses what the strongly forward
// phase does near the lit surfaces, which a table of four dimensionless inputs, fitted
// once to path traced clouds, corrects for the sun; and fluence is not direction, so
// the light that reaches the view by a chain of near-forward scatters comes from a
// closed-form series on top of the isotropic share.
//
// This module holds the solve's state, which its kernels and clouds/sphere_light.slang,
// the view's reads, share. Importing it declares that state's globals next to those
// of clouds/bench_volume.slang.

module sphere_graph;

import atmosphere.phase;
import clouds.bench_volume;
import common.constants;
import shared.bindings;
import shared.uniforms;

public ConstantBuffer<SphereGraphUniforms> graph;
// The spheres in the bench frame: xyz the centre, w the radius.
public StructuredBuffer<float4> graph_spheres;
// Per sphere: x its first cell and y how many it has; z its first neighbour and w how
// many.
public StructuredBuffer<uint4> graph_sphere_cells;
// How much of each list the cells' kernels fill is claimed (modes/cloud_cells.slang):
// at COUNTER_CELLS the cells, which every kernel a thread to a cell runs over.
public StructuredBuffer<uint> graph_counters;
// Per cell, GRAPH_CELL_STATICS, as modes/cloud_cells.slang measures them; all zero
// for a cell too small to solve. At CELL_SITE xyz its site and w its volume. From
// CELL_SOLVE, a row of GRAPH_ROW_VALUES per number of the sun's in the cell's rows of
// `graph_solution`, in their order: what the sun's deposit times each monomial gives
// it. From CELL_SKY, per row of the cell's up to UNKNOWN_LEAVING, what each harmonic
// of the sky's radiance to order 2 gives the sky's number there.
public StructuredBuffer<float4> graph_cells;
// Per cell, GRAPH_UNKNOWNS: what the frame alone gives each of its rows of
// `graph_solution`, the sun by its deposit and the sky by its light on the cell's
// exposed points.
public StructuredBuffer<float4> graph_deposits;
// Per cell, GRAPH_UNKNOWNS. Up to UNKNOWN_LEAVING over the right-hand sides, x the
// sun's and yzw the sky's red, green and blue: the value and the slope's x, y and z,
// and at UNKNOWN_LEAVING the mean light leaving the cell's exposed points. Then the
// sun's field's second order: at UNKNOWN_SQUARE xx, yy and zz, at UNKNOWN_MIXED xy, yz
// and zx.
public StructuredBuffer<float4> graph_solution;

public static const uint GRAPH_LINEAR = 4;
public static const uint GRAPH_UNKNOWNS = 7;
public static const uint UNKNOWN_LEAVING = GRAPH_LINEAR;
public static const uint UNKNOWN_SQUARE = 5;
public static const uint UNKNOWN_MIXED = 6;
// The sun's numbers in a cell's rows: one in each up to UNKNOWN_LEAVING, three in each
// past it.
public static const uint GRAPH_SUN_NUMBERS = 11;
// A matrix's row over the sun's unknowns: the first GRAPH_LINEAR, then UNKNOWN_SQUARE's
// three, then UNKNOWN_MIXED's.
public static const uint GRAPH_ROW_VALUES = 3;
public static const uint CELL_SITE = 0;
public static const uint CELL_SOLVE = 1;
public static const uint CELL_SKY = CELL_SOLVE + GRAPH_SUN_NUMBERS * GRAPH_ROW_VALUES;
// Past the sky's rows, of its radiance's nine harmonics each.
public static const uint GRAPH_CELL_STATICS = CELL_SKY + ((UNKNOWN_LEAVING + 1) * 9 + 3) / 4;
// A cell's ranges: its first face and their count, its first exchange and their count,
// and its sphere.
public static const uint RANGE_VALUES = 5;
public static const uint RANGE_FACES = 0;
public static const uint RANGE_EXCHANGES = 2;
public static const uint RANGE_SPHERE = 4;
// A face's values: in the first's x's bits the cell beyond; then a row per number of
// the sun's in the cell's rows, what the sun's unknowns there give it; then from
// FACE_SKY, per row up to UNKNOWN_LEAVING, what the sky's give the sky's number.
public static const uint FACE_SKY = 1 + GRAPH_SUN_NUMBERS * GRAPH_ROW_VALUES;
public static const uint GRAPH_FACE_VALUES = FACE_SKY + UNKNOWN_LEAVING + 1;
public static const uint COUNTERS = 5;
public static const uint COUNTER_CELLS = 0;
public static const uint COUNTER_NEIGHBOURS = 1;
public static const uint COUNTER_FACES = 2;
public static const uint COUNTER_EXCHANGES = 3;
// The lists their buffers had no room for.
public static const uint COUNTER_SPILLS = 4;
public static const float SERIES_DEPTH_MAX = 90.0;
// The transport extinction at unit density, per bench unit, which the solve takes the
// whole cloud to have.
public float graph_transport()
{
    return (1.0 - cloud_phase_mean_cosine(true)) * bench.medium.x * bench.origin.w;
}

// Whether sphere `index` has a cell to solve: one buried in others has none.
public bool sphere_solved(uint index)
{
    uint4 cells = graph_sphere_cells[index];
    for (uint cell = cells.x; cell < cells.x + cells.y; cell++)
    {
        if (graph_cells[GRAPH_CELL_STATICS * cell + CELL_SITE].w > 0.0)
            return true;
    }
    return false;
}

// The sun's ten numbers of a cell, one per monomial of its field about its site: 1, x,
// y and z; xx, yy and zz; xy, yz and zx.
public struct SunNumbers
{
    public float4 linear;
    public float3 square;
    public float3 mixed;
};

// A cell's light, as the last sweep left it.
public struct CellField
{
    public float3 site;
    // The value and the slope's x, y and z, each over the right-hand sides.
    public float4 linear[GRAPH_LINEAR];
    // The sun's second order.
    public float3 square;
    public float3 mixed;

    public __init(uint cell)
    {
        site = graph_cells[GRAPH_CELL_STATICS * cell + CELL_SITE].xyz;
        for (uint row = 0; row < GRAPH_LINEAR; row++)
            linear[row] = graph_solution[GRAPH_UNKNOWNS * cell + row];
        square = graph_solution[GRAPH_UNKNOWNS * cell + UNKNOWN_SQUARE].xyz;
        mixed = graph_solution[GRAPH_UNKNOWNS * cell + UNKNOWN_MIXED].xyz;
    }

    // The fluence at `pos` and its derivative along each axis.
    public float4 at(float3 pos, out float4 gradient[3])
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

// The share of a chain's phase past its isotropic part, 1 minus its mean cosine: the
// part the fluence's isotropic scattering already carries.
public float isotropic_share(float mean_cosine)
{
    return (1.0 - mean_cosine) / (4.0 * PI);
}
