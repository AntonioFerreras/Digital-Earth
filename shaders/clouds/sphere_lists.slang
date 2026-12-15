// The frame's spheres listed by where they lie, so that what asks of the spheres near
// a place reads a few short lists. Every cascade of clouds/brick_map.slang has cells
// at LIST_LEVELS levels, a cell of level l being 2^l bricks an axis, and lists a
// sphere at one of them: the finest whose cells are as wide as twice the sphere's
// reach, so in eight cells at most, or the coarsest for a larger one. The spheres
// near a brick or a point are then among those of the one cell that holds it at each
// level. modes/cloud_bricks.slang's kernels make the lists.

module sphere_lists;

import clouds.bench_frame;
import clouds.brick_map;
import shared.uniforms;

// Per cell, where its list starts in `list_spheres`, as `list_start` reads it.
public StructuredBuffer<uint> list_heads;
// The lists' pool: a list is its spheres' count, then their places in the sphere
// pool. The first word is the list of the cells that list nothing.
public StructuredBuffer<uint> list_spheres;

// A cell is a brick at the first level and a group of GROUP_BRICKS at the last.
public static const uint LIST_LEVELS = 4;

// The level of `cascade` that lists a sphere none of whose cloud lies past `reach` of
// its centre.
public uint list_level(uint cascade, float reach)
{
    float span = 2.0 * reach / brick_edge(cascade);
    uint level = 0;
    while (level + 1 < LIST_LEVELS && float(1u << level) < span)
        level++;
    return level;
}

// Half the length the surface's density fades over, a voxel's edge, in bricks' edges.
public static const float FADE_HALF = 0.5 / float(BRICK_VOXELS);

// None of a sphere's cloud lies past this of its centre in a cascade of bricks `edge`
// wide, the sphere's billows displacing its surface within `band`.
public float sphere_reach(float4 sphere, float2 band, float edge)
{
    return sphere.w + band.y + FADE_HALF * edge;
}

// As far from its centre as a sphere is listed: past its cloud, with the sphere light
// on, by the transport mean free path within which the light's reads blend spheres.
public float list_reach(float4 sphere, float2 band, float edge)
{
    return sphere_reach(sphere, band, edge) + ((bench.options.z & CLOUD_BENCH_SPHERE_LIGHT) != 0 ? 1.0 / graph_transport() : 0.0);
}

// The bricks of `cascade` that the cascade before covers, from `low` up to `high`:
// none for the first.
public void covered_bricks(uint cascade, out int3 low, out int3 high)
{
    int3 ext = int3(bricks.extent.xyz);
    low = ext;
    high = ext;
    if (cascade > 0)
    {
        low = int3(round((bricks.corners[cascade - 1].xyz - bricks.corners[cascade].xyz) / brick_edge(cascade)));
        high = low + int3(round(float3(ext) * (brick_edge(cascade - 1) / brick_edge(cascade))));
    }
}

// The cells a cascade has at the levels before `level`.
uint cells_before(uint level)
{
    uint cells = 0;
    for (uint finer = 0; finer < level; finer++)
    {
        uint3 d = bricks.extent.xyz >> finer;
        cells += d.x * d.y * d.z;
    }
    return cells;
}

// The cells of all the cascades and levels.
public uint list_cells()
{
    return bricks.size.y * cells_before(LIST_LEVELS);
}

// A cell's head once its list has a place in the pool, with that place below it.
public static const uint LIST_PLACED = 1u << 31;

// Where the list of a cell whose head is `head` starts in the pool: the pool's first
// word, the list of nothing, for a cell that has none.
public uint list_start(uint head)
{
    return (head & LIST_PLACED) != 0 ? head & ~LIST_PLACED : 0;
}

// Where the lists' heads hold the cell at `cell` of `level` in `cascade`.
public uint list_cell(uint cascade, uint level, uint3 cell)
{
    uint3 d = bricks.extent.xyz >> level;
    return cascade * cells_before(LIST_LEVELS) + cells_before(level) + (cell.z * d.y + cell.y) * d.x + cell.x;
}
