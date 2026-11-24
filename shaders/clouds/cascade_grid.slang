// The geometry of the clouds' cascades (src/render/clouds/Cascades.zig): nested cubes of
// bricks about the camera, cascade c's bricks twice the edge of cascade c - 1's, every
// cascade the same count of them an axis. A point belongs to the finest cascade that
// holds it. A cascade keeps its bricks by their place in its own lattice, wrapped to
// its size, so that a step of the camera moves no brick that stays within it.
//
// Importing this module declares the cascades' uniforms; clouds/sphere_lists.slang holds
// what the bricks keep, for those that read it.

module cascade_grid;

public static const uint CASCADES_MAX = 12;
public static const uint NO_CASCADE = 0xffffffff;

public struct CascadeUniforms
{
    // x: the bricks per axis of a cascade, a power of two; y: the cascades; z: the
    // elements of `cascade_lists` each cascade has.
    public uint4 size;
    // x: the edge of cascade 0's bricks, in the frame the spheres are in; y: how far
    // from a sphere's surface the cloud's own may lie.
    public float4 edge;
    // xyz: the least and the greatest corner of a box that holds every sphere.
    public float4 bounds_low;
    public float4 bounds_high;
    // Per cascade, xyz: its first brick along each axis, in its own lattice.
    public int4 firsts[CASCADES_MAX];
};

public ConstantBuffer<CascadeUniforms> cascades;

// A brick's values in the cascades' table: where its list of spheres starts and how
// many it holds.
public static const uint BRICK_VALUES = 2;
public static const uint BRICK_FIRST = 0;
public static const uint BRICK_COUNT = 1;
// A list's element: a sphere, with LIST_UNSOLVED set where it has no cell to solve, so
// that the light's read passes it by.
public static const uint LIST_UNSOLVED = 0x80000000;
public static const uint LIST_SPHERE = 0x7fffffff;

public float brick_edge(uint cascade)
{
    return cascades.edge.x * float(1u << cascade);
}

// Half the diagonal of `cascade`'s bricks.
public float half_diagonal(uint cascade)
{
    return 0.5 * sqrt(3.0) * brick_edge(cascade);
}

// The brick of `cascade`'s lattice that holds `pos`.
public int3 brick_at(float3 pos, uint cascade)
{
    return int3(floor(pos / brick_edge(cascade)));
}

public float3 brick_centre(int3 brick, uint cascade)
{
    return (float3(brick) + 0.5) * brick_edge(cascade);
}

public bool cascade_holds(uint cascade, int3 brick)
{
    int3 within = brick - cascades.firsts[cascade].xyz;
    return all(within >= 0) && all(within < int(cascades.size.x));
}

// Where `cascade` keeps `brick`, among every cascade's: the two's complement of a
// lattice place masks to its place modulo the size.
public uint brick_slot(uint cascade, int3 brick)
{
    uint size = cascades.size.x;
    uint3 wrapped = uint3(brick) & (size - 1);
    return size * size * size * cascade + wrapped.x + size * (wrapped.y + size * wrapped.z);
}

// The finest cascade that holds `pos`, or NO_CASCADE past them all.
public uint cascade_at(float3 pos)
{
    for (uint cascade = 0; cascade < cascades.size.y; cascade++)
    {
        if (cascade_holds(cascade, brick_at(pos, cascade)))
            return cascade;
    }
    return NO_CASCADE;
}

// The bricks of `cascade` that the box from `low` to `high` meets: the first along each
// axis, and one past the last.
public struct BrickSpan
{
    public int3 low;
    public int3 high;

    public __init(float3 box_low, float3 box_high, uint cascade)
    {
        float edge = brick_edge(cascade);
        int3 first = cascades.firsts[cascade].xyz;
        low = max(int3(floor(box_low / edge)), first);
        high = min(int3(floor(box_high / edge)) + 1, first + int(cascades.size.x));
    }
};
