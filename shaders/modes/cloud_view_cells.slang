// Lists the clouds' spheres in the cells of the view (clouds/view_cells.slang), anew
// each frame: every cell's count is cleared, each sphere counts itself into the cells
// it may show in, each cell claims as long a stretch of the lists, and each sphere
// writes itself into its cells' stretches. A list's order is whatever the threads'
// was.

import clouds.bench_volume;
import clouds.cloud_record;
import clouds.sphere_pool;
import clouds.view_cells;
import common.constants;
import shared.bindings;
import shared.uniforms;

RWStructuredBuffer<uint> view_cell_table_target;
RWStructuredBuffer<uint> view_lists_target;
// The lists' length so far.
RWStructuredBuffer<uint> view_cursor;

// Along one axis of the image plane, how far either way the sphere of radius `radius`
// reaches, its centre `side` along the axis and `ahead` along the view: the tangents
// of the angles to its two tangent planes through the eye that hold the other axis,
// one without end where the sphere crosses the eye's own plane.
float2 plane_reach(float side, float ahead, float radius)
{
    float apart = side * side + ahead * ahead;
    if (apart <= radius * radius)
        return float2(-FLOAT_MAX, FLOAT_MAX);
    float centre = atan2(side, ahead);
    float half = asin(radius / sqrt(apart));
    return float2(centre - half > -0.5 * PI ? tan(centre - half) : -FLOAT_MAX,
                  centre + half < 0.5 * PI ? tan(centre + half) : FLOAT_MAX);
}

// The cells a sphere may show in: tiles and slices from `low` up to `high`, none where
// they are equal.
struct CellRange
{
    uint3 low;
    uint3 high;

    __init(float4 sphere)
    {
        float3 v = sphere.xyz - to_bench(frame.camera_position.xyz);
        float ahead = dot(v, bench_direction(frame.camera_forward.xyz));
        low = 0;
        high = 0;
        if (ahead + sphere.w <= 0.0)
            return;
        float half_height = frame.camera_forward.w;
        float2 x = plane_reach(dot(v, bench_direction(frame.camera_right.xyz)), ahead, sphere.w) / (half_height * frame.camera_right.w);
        float2 y = plane_reach(dot(v, bench_direction(frame.camera_up.xyz)), ahead, sphere.w) / half_height;
        float2 size = float2(frame.frame.yz);
        float2 tiles = float2(cells.size.xy);
        float tile = float(cells.size.w);
        float2 first = clamp(floor((0.5 * float2(x.x, y.x) + 0.5) * size / tile), 0.0, tiles);
        float2 last = clamp(floor((0.5 * float2(x.y, y.y) + 0.5) * size / tile) + 1.0, 0.0, tiles);
        float apart = length(v);
        low = uint3(uint2(first), slice_of(max(apart - sphere.w, 0.0)));
        high = uint3(uint2(last), slice_of(apart + sphere.w) + 1);
        if (any(high.xy <= low.xy))
            high = low;
    }
};

// The pool's sphere `index`, as large as its cloud's billows may make it.
float4 billowed(uint index)
{
    float4 sphere = cloud_spheres[index];
    sphere.w = max(sphere.w + sphere_bands[index].y, 0.0);
    return sphere;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_cells(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread_index(thread);
    if (cell == 0)
        view_cursor[0] = 0;
    if (cell < cell_count())
        view_cell_table_target[CELL_VALUES * cell + 1] = 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void count_cells(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    if (!sphere_grown(index))
        return;
    CellRange range = CellRange(billowed(index));
    for (uint slice = range.low.z; slice < range.high.z; slice++)
        for (uint y = range.low.y; y < range.high.y; y++)
            for (uint x = range.low.x; x < range.high.x; x++)
                InterlockedAdd(view_cell_table_target[CELL_VALUES * cell_index(uint2(x, y), slice) + 1], 1);
}

// A cell's count becomes where its list starts, and counts again as the list fills.
[shader("compute")]
[numthreads(64, 1, 1)]
void claim_cells(uint3 thread: SV_DispatchThreadID)
{
    uint cell = thread_index(thread);
    if (cell >= cell_count())
        return;
    uint first;
    InterlockedAdd(view_cursor[0], view_cell_table_target[CELL_VALUES * cell + 1], first);
    view_cell_table_target[CELL_VALUES * cell] = first;
    view_cell_table_target[CELL_VALUES * cell + 1] = 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fill_cells(uint3 thread: SV_DispatchThreadID)
{
    uint index = thread_index(thread);
    if (!sphere_grown(index))
        return;
    CellRange range = CellRange(billowed(index));
    for (uint slice = range.low.z; slice < range.high.z; slice++)
        for (uint y = range.low.y; y < range.high.y; y++)
            for (uint x = range.low.x; x < range.high.x; x++)
            {
                uint cell = cell_index(uint2(x, y), slice);
                uint place;
                InterlockedAdd(view_cell_table_target[CELL_VALUES * cell + 1], 1, place);
                place += view_cell_table_target[CELL_VALUES * cell];
                if (place < cells.room.x)
                    view_lists_target[place] = index;
            }
}
