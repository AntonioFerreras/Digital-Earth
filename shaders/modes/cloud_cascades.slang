// The sphere lists of the clouds' cascades (clouds/cascade_grid.slang), built a cascade at
// a time by src/render/clouds/Cascades.zig: per brick every sphere that holds a point
// of it, which a ray through the brick may meet, and the spheres the light's read
// blends anywhere in it (clouds/sphere_light.slang), of any number. A sphere visits
// the bricks about it three times: to leave each the gap to the nearest sphere, to be
// counted in those that list it, and, once each brick has claimed a range of the
// lists' elements for its count, to fill its place in it. Before the light's cells are
// measured no sphere is known to have one, and a list holds the spheres that reach its
// brick alone, as the cells' kernels need them.

import clouds.bench_volume;
import clouds.cascade_grid;
import clouds.sphere_graph;
import common.constants;
import shared.bindings;
import shared.uniforms;

struct ListUniforms
{
    // x: the cascade being built; y: whether the light's cells are measured.
    uint4 build;
};

ConstantBuffer<ListUniforms> lists;
RWStructuredBuffer<uint> cascade_bricks_target;
RWStructuredBuffer<uint> cascade_lists_target;
// Per brick of the cascade being built, SCRATCH_VALUES: the gap from its centre to the
// nearest sphere's surface, as `orderable` bits, and how much of its list is filled.
RWStructuredBuffer<uint> cascade_scratch;
// Per cascade, how many of its lists' elements are claimed.
RWStructuredBuffer<uint> cascade_cursors;

static const uint SCRATCH_VALUES = 2;
static const uint SCRATCH_GAP = 0;
static const uint SCRATCH_FILLED = 1;

// A float as a uint that orders as it does, for the atomics.
uint orderable(float value)
{
    uint bits = asuint(value);
    return (bits & 0x80000000) != 0 ? ~bits : bits | 0x80000000;
}

float ordered(uint bits)
{
    return asfloat((bits & 0x80000000) != 0 ? bits & 0x7fffffff : ~bits);
}

// A brick's centre lies no farther than this from the surface of the sphere nearest it
// where any of the brick holds cloud.
float gap_bound(uint cascade)
{
    return cascades.edge.y + half_diagonal(cascade);
}

bool blends_across()
{
    return (bench.options.z & CLOUD_BENCH_GRAPH_BLEND_ACROSS) != 0;
}

// How far from a brick's centre the surface of a sphere it lists may lie, where the
// nearest's lies `least` from it: every sphere that holds a point of the brick lies
// within half its diagonal of the centre, and the sphere nearest any of its points
// within a whole diagonal of the one nearest the centre, as a sphere's distance changes
// no faster than the point moves. Blending across, the spheres a transport mean free
// path farther than the nearest count too.
float list_reach(float least, uint cascade)
{
    float diagonal = 2.0 * half_diagonal(cascade);
    return blends_across() ? least + diagonal + 1.0 / graph_transport() : max(least + diagonal, 0.5 * diagonal);
}

// The bricks of `cascade` whose centres lie within `reach` of `sphere`'s surface lie
// among these: the first along each axis, and one past the last.
struct Span
{
    int3 low;
    int3 high;

    __init(float4 sphere, float reach, uint cascade)
    {
        float edge = brick_edge(cascade);
        float3 extent = sphere.w + reach;
        int3 first = cascades.firsts[cascade].xyz;
        low = max(int3(ceil((sphere.xyz - extent) / edge - 0.5)), first);
        high = min(int3(floor((sphere.xyz + extent) / edge - 0.5)) + 1, first + int(cascades.size.x));
    }
};

// Where the cascade being built keeps `brick`, among its own.
uint local_slot(int3 brick)
{
    uint size = cascades.size.x;
    uint3 wrapped = uint3(brick) & (size - 1);
    return wrapped.x + size * (wrapped.y + size * wrapped.z);
}

float gap_at(int3 brick, uint cascade, float4 sphere)
{
    return distance(brick_centre(brick, cascade), sphere.xyz) - sphere.w;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void clear_bricks(uint3 thread: SV_DispatchThreadID)
{
    uint size = cascades.size.x;
    if (any(thread >= size))
        return;
    uint cascade = lists.build.x;
    uint slot = thread.x + size * (thread.y + size * thread.z);
    cascade_scratch[SCRATCH_VALUES * slot + SCRATCH_GAP] = orderable(FLOAT_MAX);
    cascade_scratch[SCRATCH_VALUES * slot + SCRATCH_FILLED] = 0;
    uint brick = BRICK_VALUES * (size * size * size * cascade + slot);
    cascade_bricks_target[brick + BRICK_FIRST] = 0;
    cascade_bricks_target[brick + BRICK_COUNT] = 0;
    if (slot == 0)
        cascade_cursors[cascade] = 0;
}

// Whether `sphere` holds a point of `brick`.
bool reaches(int3 brick, uint cascade, float4 sphere)
{
    float edge = brick_edge(cascade);
    float3 low = float3(brick) * edge;
    float3 d = sphere.xyz - clamp(sphere.xyz, low, low + edge);
    return dot(d, d) <= sphere.w * sphere.w;
}

// Whether sphere `index` is known to have a cell to solve.
bool solved(uint index)
{
    return lists.build.y != 0 && sphere_solved(index);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void near_spheres(uint3 thread: SV_DispatchThreadID)
{
    if (thread.x >= graph.counts.x || !solved(thread.x))
        return;
    uint cascade = lists.build.x;
    float4 sphere = graph_spheres[thread.x];
    float bound = gap_bound(cascade);
    Span span = Span(sphere, bound, cascade);
    for (int z = span.low.z; z < span.high.z; z++)
        for (int y = span.low.y; y < span.high.y; y++)
            for (int x = span.low.x; x < span.high.x; x++)
            {
                int3 brick = int3(x, y, z);
                float gap = gap_at(brick, cascade, sphere);
                if (gap <= bound)
                    InterlockedMin(cascade_scratch[SCRATCH_VALUES * local_slot(brick) + SCRATCH_GAP], orderable(gap));
            }
}

// Whether the brick whose nearest sphere's surface lies `least` from its centre lists a
// sphere whose own lies `gap` from it.
bool listed(float gap, float least, uint cascade)
{
    return least != FLOAT_MAX && gap <= list_reach(least, cascade);
}

// The span of the bricks that may list a sphere: one with a cell wherever the read may
// blend it, one without where it reaches.
Span list_span(float4 sphere, uint cascade, bool blended)
{
    return Span(sphere, blended ? list_reach(gap_bound(cascade), cascade) : half_diagonal(cascade), cascade);
}

// Whether `brick` lists `sphere`.
bool lists_sphere(int3 brick, uint cascade, float4 sphere, bool blended)
{
    float least = ordered(cascade_scratch[SCRATCH_VALUES * local_slot(brick) + SCRATCH_GAP]);
    return blended ? listed(gap_at(brick, cascade, sphere), least, cascade) : reaches(brick, cascade, sphere);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void count_spheres(uint3 thread: SV_DispatchThreadID)
{
    if (thread.x >= graph.counts.x)
        return;
    uint cascade = lists.build.x;
    uint size = cascades.size.x;
    float4 sphere = graph_spheres[thread.x];
    bool blended = solved(thread.x);
    Span span = list_span(sphere, cascade, blended);
    for (int z = span.low.z; z < span.high.z; z++)
        for (int y = span.low.y; y < span.high.y; y++)
            for (int x = span.low.x; x < span.high.x; x++)
            {
                int3 brick = int3(x, y, z);
                if (lists_sphere(brick, cascade, sphere, blended))
                    InterlockedAdd(cascade_bricks_target[BRICK_VALUES * (size * size * size * cascade + local_slot(brick)) + BRICK_COUNT], 1);
            }
}

// A brick's range of the lists' elements, or no list where the cascade's are spent.
[shader("compute")]
[numthreads(4, 4, 4)]
void claim_lists(uint3 thread: SV_DispatchThreadID)
{
    uint size = cascades.size.x;
    if (any(thread >= size))
        return;
    uint cascade = lists.build.x;
    uint brick = BRICK_VALUES * (size * size * size * cascade + thread.x + size * (thread.y + size * thread.z));
    uint count = cascade_bricks_target[brick + BRICK_COUNT];
    if (count == 0)
        return;
    uint first;
    InterlockedAdd(cascade_cursors[cascade], count, first);
    if (first + count > cascades.size.z)
        cascade_bricks_target[brick + BRICK_COUNT] = 0;
    else
        cascade_bricks_target[brick + BRICK_FIRST] = cascades.size.z * cascade + first;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fill_lists(uint3 thread: SV_DispatchThreadID)
{
    if (thread.x >= graph.counts.x)
        return;
    uint cascade = lists.build.x;
    uint size = cascades.size.x;
    float4 sphere = graph_spheres[thread.x];
    bool blended = solved(thread.x);
    Span span = list_span(sphere, cascade, blended);
    for (int z = span.low.z; z < span.high.z; z++)
        for (int y = span.low.y; y < span.high.y; y++)
            for (int x = span.low.x; x < span.high.x; x++)
            {
                int3 brick = int3(x, y, z);
                uint slot = local_slot(brick);
                uint entry = BRICK_VALUES * (size * size * size * cascade + slot);
                if (cascade_bricks_target[entry + BRICK_COUNT] == 0 || !lists_sphere(brick, cascade, sphere, blended))
                    continue;
                uint place;
                InterlockedAdd(cascade_scratch[SCRATCH_VALUES * slot + SCRATCH_FILLED], 1, place);
                cascade_lists_target[cascade_bricks_target[entry + BRICK_FIRST] + place] = thread.x | (blended ? 0 : LIST_UNSOLVED);
            }
}

// The spheres filled a list in the order their threads ran. Sorted by rising gap from
// the brick's centre, a read can stop at the first sphere too far to count, and the
// list reads the same from build to build.
[shader("compute")]
[numthreads(4, 4, 4)]
void sort_lists(uint3 thread: SV_DispatchThreadID)
{
    uint size = cascades.size.x;
    if (any(thread >= size))
        return;
    uint cascade = lists.build.x;
    // The brick of the cascade kept at `thread`: the one within its span that wraps
    // there.
    int3 origin = cascades.firsts[cascade].xyz;
    int3 brick = origin + int3((thread - uint3(origin)) & (size - 1));
    uint entry = BRICK_VALUES * (size * size * size * cascade + thread.x + size * (thread.y + size * thread.z));
    uint first = cascade_bricks_target[entry + BRICK_FIRST];
    uint count = cascade_bricks_target[entry + BRICK_COUNT];
    for (uint placed = 1; placed < count; placed++)
    {
        uint sphere = cascade_lists_target[first + placed];
        float gap = gap_at(brick, cascade, graph_spheres[sphere & LIST_SPHERE]);
        uint slot = placed;
        for (; slot > 0; slot--)
        {
            uint before = cascade_lists_target[first + slot - 1];
            float gap_before = gap_at(brick, cascade, graph_spheres[before & LIST_SPHERE]);
            if (gap_before < gap || (gap_before == gap && (before & LIST_SPHERE) < (sphere & LIST_SPHERE)))
                break;
            cascade_lists_target[first + slot] = before;
        }
        cascade_lists_target[first + slot] = sphere;
    }
}
