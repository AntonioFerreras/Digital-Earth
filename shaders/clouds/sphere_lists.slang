// The frame's spheres listed by where they lie, so that what asks of the spheres near
// a place reads a few short lists. Every cascade of clouds/brick_map.slang has cells
// at LIST_LEVELS levels, a cell of level l being 2^l bricks an axis, and lists a
// sphere at one of them: the finest whose cells are as wide as twice the sphere's
// reach, so in eight cells at most, or the coarsest for a larger one. The spheres
// near a brick or a point are then among those of the one cell that holds it at each
// level. modes/cloud_bricks.slang's kernels make the lists.

module sphere_lists;

import clouds.brick_map;
import shared.uniforms;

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

// The cells a cascade has at the levels before `level`.
uint cells_before(uint level)
{
    uint cells = 0;
    for (uint finer = 0; finer < level; finer++)
    {
        uint side = bricks.size.x >> finer;
        cells += side * side * side;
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
    uint side = bricks.size.x >> level;
    return cascade * cells_before(LIST_LEVELS) + cells_before(level) + (cell.z * side + cell.y) * side + cell.x;
}
