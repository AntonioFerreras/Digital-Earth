// The sphere light (docs/research/20261121-sphere-graph-light.md,
// docs/outlines/20261124_4-per-frame-sphere-light.md): all the light the clouds'
// spheres scatter towards the view, made anew each frame from the frame's spheres
// (clouds/sphere_pool.slang).
//
// Light that has scattered often diffuses, in a medium rescaled so that a forward
// scatter counts as none: of the transport extinction sigma' = (1 - g) sigma, with the
// diffusion constant D = 1 / (3 sigma'). Each sphere owns a cell, the part of its ball
// nearer to it than to any other sphere by the power distance. A cell carries, per
// right-hand side, a fluence
//
//     phi(x) = value + slope . d + d . second d,   d = x - the sphere's centre,
//
// `second` a symmetric matrix that only the sun's light has: its deposit falls off
// within a transport mean free path of the lit surface, which bends the fluence more
// than the sky's light does. The right-hand sides are the sun's, per unit of its
// irradiance, and the sky's in each colour channel. A cell's equations are the
// diffusion's weak form tested by each of its field's monomials, 1, x, y, z, x^2, y^2,
// z^2, xy, yz and zx of d: all ten for the sun, the first GRAPH_LINEAR for the sky.
// They balance the light deposited in the cell against what diffuses through its
// volume, what passes the faces it shares with the cells of overlapping spheres, and
// what its exposed surface leaks, half the fluence there, less twice the light
// arriving there from the sky and from the cells it sees.
//
// A sphere more than `graph.reach.z` transport mean free paths in radius is cut: its
// cell is shared out among the sites of a pattern inside it, each site's cell the part
// nearest it, with a field about the site
// (docs/outlines/20261126-sphere-light-cut-cells.md).
//
// This module holds what the cells' kernels (modes/cloud_cells.slang) leave of a
// frame's cells. A sphere's whole cell is found at its place in the pool, a cut
// sphere's cells past the pool's places, from `graph.capacities.z` on.

module sphere_graph;

import atmosphere.phase;
import clouds.bench_frame;
import common.constants;
import common.geometry;
import shared.uniforms;

public ConstantBuffer<SphereGraphUniforms> graph;

// The monomials of a cell's field for the sun.
public static const uint GRAPH_BASIS = 10;
// Those of its field for the sky.
public static const uint GRAPH_LINEAR = 4;
// A cell's rows of numbers. Up to UNKNOWN_LEAVING over the right-hand sides, x the
// sun's and yzw the sky's red, green and blue: the value and the slope's x, y and z,
// and at UNKNOWN_LEAVING the mean light leaving the cell's exposed points. Then the
// sun's field's second order: at UNKNOWN_SQUARE xx, yy and zz, at UNKNOWN_MIXED xy, yz
// and zx.
public static const uint GRAPH_UNKNOWNS = 7;
public static const uint UNKNOWN_LEAVING = GRAPH_LINEAR;
public static const uint UNKNOWN_SQUARE = 5;
public static const uint UNKNOWN_MIXED = 6;
// The sun's numbers in a cell's rows, in their order: one in each up to
// UNKNOWN_LEAVING, three in each past it.
public static const uint GRAPH_SUN_NUMBERS = 11;
// The sky's: one in each row up to UNKNOWN_LEAVING.
public static const uint GRAPH_SKY_NUMBERS = GRAPH_LINEAR + 1;
// A matrix's row over the sun's equations: the first GRAPH_LINEAR, then three, then
// three, an element of a float4 each.
public static const uint GRAPH_ROW_VALUES = 3;

// A cell's float4s. At CELL_SITE xyz its sphere's centre and w its volume, zero for a
// cell too small to solve. From CELL_SOLVE a row of GRAPH_ROW_VALUES per number of
// the sun's: what a unit given to each of its equations gives that number. From
// CELL_SKY a float4 per number of the sky's, likewise over its equations. At
// CELL_EXPOSED x one over its exposed points' count, zero for none, and y the area
// of its sphere's surface a point stands for.
public static const uint CELL_SITE = 0;
public static const uint CELL_SOLVE = 1;
public static const uint CELL_SKY = CELL_SOLVE + GRAPH_SUN_NUMBERS * GRAPH_ROW_VALUES;
public static const uint CELL_EXPOSED = CELL_SKY + GRAPH_SKY_NUMBERS;
public static const uint GRAPH_CELL_VALUES = CELL_EXPOSED + 1;

// A sphere's words: the first of the spheres whose balls overlap its own in the
// neighbours' pool, how many they are, and how many of them are written so far; then
// the first of its cut cells among the cut spheres' and their count, none where it is
// whole.
public static const uint RANGE_VALUES = 5;
public static const uint RANGE_CUT_FIRST = 3;
public static const uint RANGE_CUT_COUNT = 4;
// A neighbour's words: its sphere; a bit per sample of the disc the two spheres'
// surfaces meet in, set where the two cells share a face there; and as a float's bits
// the weight of the fluence's jump across that face.
public static const uint NEIGHBOUR_VALUES = 3;
public static const uint NEIGHBOUR_SAMPLES = 1;
public static const uint NEIGHBOUR_JUMP = 2;

// The cells a cell's exposed points take light from at most, and a slot's floats: as
// bits one more than the cell the light leaves, zero for an empty slot; what a unit
// of light leaving that cell gives each of this cell's equations; and its share of
// the light arriving at this cell's exposed points.
public static const uint EXCHANGES_MAX = 32;
public static const uint EXCHANGE_VALUES = GRAPH_BASIS + 2;
public static const uint EXCHANGE_SHARE = GRAPH_BASIS + 1;

public static const uint COUNTER_NEIGHBOURS = 0;
// The spheres the neighbours' pool had no room for, and the cells whose exchanges had
// no slot left.
public static const uint COUNTER_NEIGHBOUR_SPILLS = 1;
public static const uint COUNTER_EXCHANGE_SPILLS = 2;
// The cut spheres' cells, the spheres left whole for want of room for theirs, and
// the cut cells with more faces than they have slots for.
public static const uint COUNTER_CUT_CELLS = 3;
public static const uint COUNTER_CUT_SPILLS = 4;
public static const uint COUNTER_CUT_FACE_SPILLS = 5;
public static const uint COUNTERS = 6;

// The samples of the disc where two spheres' surfaces meet, to `cut_spread` of the
// most cells either sphere has.
public static const uint FACE_SAMPLES = 7;
// Those of the disc a face between two cells of one sphere is found on: it lies on
// the plane midway between the two sites, about the point midway, its radius
// SPLIT_RADIUS times the sites' distance.
public static const uint SPLIT_SAMPLES = 61;
public static const float SPLIT_RADIUS = 1.0;
// A cut cell's slots for faces, and a face's words: one more than the cell past it,
// zero for an empty slot; a bit per sample of its disc, set where the two cells
// share the face there, in two words; and as a float's bits the weight of the
// fluence's jump across it.
public static const uint CUT_FACES_MAX = 32;
public static const uint CUT_FACE_VALUES = 4;
public static const uint CUT_FACE_SAMPLES = 1;
public static const uint CUT_FACE_JUMP = 3;
public static const float GOLDEN_ANGLE = PI * (3.0 - sqrt(5.0));

// Direction `index` of `count` spread evenly over the sphere by a Fibonacci spiral,
// from +z to -z.
public float3 fibonacci(uint index, uint count)
{
    float i = float(index) + 0.5;
    float z = 1.0 - 2.0 * i / float(count);
    float ring = sqrt(1.0 - z * z);
    return float3(ring * cos(i * GOLDEN_ANGLE), ring * sin(i * GOLDEN_ANGLE), z);
}

// The sites a cut sphere has at most.
public static const uint CUT_SITES_MAX = 27;

// How many sites the pattern of a sphere of `radius` has: the fewest of 7, 15 and 27
// that leave a cell, taken as a ball of the sphere's volume over the count, no more
// than `limit` transport mean free paths in radius, and 27 where none does; one, the
// sphere whole, where it is that small or no sphere is cut.
public uint cut_sites(float radius, float transport, float limit)
{
    float depth = transport * radius / limit;
    float need = depth * depth * depth;
    return !(limit > 0.0) || need <= 1.0 ? 1 : need <= 7.0 ? 7 : need <= 15.0 ? 15 : 27;
}

// Site `index` of a pattern of `count`, in the sphere's radii from its centre: the
// centre; then shells towards the cube's six faces and eight corners, and for 27 one
// of twelve more over a spiral.
public float3 cut_site(uint count, uint index)
{
    if (index == 0)
        return 0.0;
    uint shell = index - 1;
    float3 towards;
    if (shell < 6)
    {
        towards = 0.0;
        towards[shell / 2] = (shell & 1) == 0 ? 1.0 : -1.0;
    }
    else if (shell < 14)
    {
        uint corner = shell - 6;
        towards = float3((corner & 1) != 0 ? 1.0 : -1.0, (corner & 2) != 0 ? 1.0 : -1.0, (corner & 4) != 0 ? 1.0 : -1.0) / sqrt(3.0);
    }
    else
    {
        return 0.85 * fibonacci(shell - 14, 12);
    }
    return (count == 7 ? 0.84 : count == 15 ? 0.8 : 0.45) * towards;
}

// What a cut sphere's counts of samples over a surface grow by with its `cells`: their
// count to the two thirds, rounded up.
public uint cut_spread(uint cells)
{
    uint spread = 1;
    while (spread * spread * spread < cells * cells)
        spread++;
    return spread;
}

// The samples of the disc where the surfaces of two spheres meet, of `cells` and
// `other_cells` cut cells, none for a whole one.
public uint face_samples(uint cells, uint other_cells)
{
    return FACE_SAMPLES * cut_spread(max(max(cells, other_cells), 1));
}

// A cut cell's word: its sphere's place, its site in the pattern from
// CUT_OWNER_SITE_SHIFT, and the pattern's count from CUT_OWNER_COUNT_SHIFT.
public static const uint CUT_OWNER_SITE_SHIFT = 20;
public static const uint CUT_OWNER_COUNT_SHIFT = 26;

// Point `k` of `count` spread evenly over the unit disc, in the plane square to z.
public float3 disc_point(uint k, uint count)
{
    float radius = sqrt((float(k) + 0.5) / float(count));
    return float3(radius * cos(float(k) * GOLDEN_ANGLE), radius * sin(float(k) * GOLDEN_ANGLE), 0.0);
}

// The monomials at the offset `d` from a cell's site, and their gradients there.
public struct Monomials
{
    public float value[GRAPH_BASIS];
    public float3 slope[GRAPH_BASIS];

    public __init(float3 d)
    {
        value = { 1.0, d.x, d.y, d.z, d.x * d.x, d.y * d.y, d.z * d.z, d.x * d.y, d.y * d.z, d.z * d.x };
        slope = { float3(0.0), float3(1.0, 0.0, 0.0), float3(0.0, 1.0, 0.0), float3(0.0, 0.0, 1.0), float3(2.0 * d.x, 0.0, 0.0),
                  float3(0.0, 2.0 * d.y, 0.0), float3(0.0, 0.0, 2.0 * d.z), float3(d.y, d.x, 0.0), float3(0.0, d.z, d.y), float3(d.z, 0.0, d.x) };
    }
};

// A disc that holds the face two cells share, and its samples.
public struct FaceDisc
{
    public float3 centre;
    // Out of the cell the disc is made for.
    public float3 normal;
    // The samples are laid out about the normal out of the first of the two cells, so
    // that both sides find the same ones.
    float3 axis;
    public float radius;
    public uint samples;

    // Where the surface of the pool's sphere `other_index` meets that of `index`, on
    // the plane of equal power distance, with `count` samples.
    public __init(float4 own, uint index, float4 other, uint other_index, uint count)
    {
        float3 between = other.xyz - own.xyz;
        float apart = length(between);
        normal = between / apart;
        axis = index < other_index ? normal : -normal;
        float plane = (apart * apart + own.w * own.w - other.w * other.w) / (2.0 * apart);
        centre = own.xyz + plane * normal;
        radius = sqrt(max(own.w * own.w - plane * plane, 0.0));
        samples = count;
    }

    // Between the cells of one sphere about `site` and `other_site`, `first` where the
    // disc's own cell comes before the other among the sphere's.
    public __init(float3 site, float3 other_site, bool first)
    {
        float3 between = other_site - site;
        float apart = length(between);
        normal = between / apart;
        axis = first ? normal : -normal;
        centre = 0.5 * (site + other_site);
        radius = SPLIT_RADIUS * apart;
        samples = SPLIT_SAMPLES;
    }

    public float3 sample(uint k)
    {
        return centre + local_to_world(radius * disc_point(k, samples), axis);
    }

    // The area of the disc a sample stands for.
    public float weight()
    {
        return PI * radius * radius / float(samples);
    }
};

