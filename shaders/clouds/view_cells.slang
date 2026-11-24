// The cells of the camera's view (src/render/clouds/ViewCells.zig): the frame in
// tiles, each tile's rays in slices by distance, every later slice the same number of
// times deeper than the one before, so that a cell is about as deep as it is wide
// wherever it lies. Each cell lists the spheres a ray of its tile may meet within its
// slice, which modes/cloud_view_cells.slang's kernels list anew each frame.

module view_cells;

import common.constants;
import shared.uniforms;

public ConstantBuffer<ViewCellsUniforms> cells;
// CELL_VALUES a cell: where its list starts in `view_lists`, and its length.
public StructuredBuffer<uint> view_cell_table;
// Places in the pool (clouds/sphere_pool.slang).
public StructuredBuffer<uint> view_lists;

public static const uint CELL_VALUES = 2;

public uint cell_count()
{
    return cells.size.x * cells.size.y * cells.size.z;
}

public uint cell_index(uint2 tile, uint slice)
{
    return (slice * cells.size.y + tile.y) * cells.size.x + tile.x;
}

// The slice that holds the distance `t` along a ray; the last holds all past it.
public uint slice_of(float t)
{
    if (t < cells.slices.x)
        return 0;
    return min(1 + uint(log(t / cells.slices.x) / cells.slices.y), cells.size.z - 1);
}

// Where `slice` starts and ends along a ray.
public float2 slice_span(uint slice)
{
    float start = slice == 0 ? 0.0 : cells.slices.x * exp(float(slice - 1) * cells.slices.y);
    float end = slice + 1 == cells.size.z ? FLOAT_MAX : cells.slices.x * exp(float(slice) * cells.slices.y);
    return float2(start, end);
}

// A cell's list: `count` places from `first` of `view_lists`, cut where the lists ran
// out of room.
public struct CellList
{
    public uint first;
    public uint count;

    public __init(uint cell)
    {
        first = view_cell_table[CELL_VALUES * cell];
        count = min(view_cell_table[CELL_VALUES * cell + 1], cells.room.x - min(first, cells.room.x));
    }
};
