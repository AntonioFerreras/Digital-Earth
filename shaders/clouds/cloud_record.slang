// A cloud as the host places it, and the block of spheres it grows into
// (modes/cloud_spheres.slang): a cloud's sphere k is CLOUD_SPHERES_MAX times the
// cloud's index plus k wherever spheres are counted, and a block's unused places hold
// spheres of no radius.

module cloud_record;

// The most spheres a cloud grows: a congestus's base, its tall body's columns, its
// turrets and what grows on them.
public static const uint CLOUD_SPHERES_MAX = 1024;
// The most a cloud of the recipe's grows, its two rows, its tower and every sphere
// grown on them, as it was made.
public static const uint RECIPE_SPHERES_MAX = 128;
public static const uint NO_PARENT = 0xffffffff;

// The low 16 bits of seed.w hold the lifecycle. Include the growth mode
// in the cached record so a tile switching between mounds and scraps regrows.
public static const uint FRACTUS_PATCH = 1u << 16;

public struct CloudRecord
{
    // xyz: where the recipe's origin lies; w: lengths per recipe unit.
    public float4 place;
    // x, y: the cosine and the sine of its turn about the vertical; z: the air its two
    // parts keep between them, in recipe units, or zero for a cloud left whole; w: the
    // part of its radius the last sphere has where the cloud grows as many as it may.
    public float4 turn;
    // x: its seed; y: the spheres it grows at most, the recipe's first, largest ones;
    // z: the scales of billows that displace its surface, none for the plain union;
    // w: low 16 bits encode cumulus lifecycle (0 = legacy/neutral 0.5, 1..65535 = [0, 1]
    // from actively growing to mature to decaying/passive). Bit 16 marks a fractus patch.
    public uint4 seed;
    // x: not zero where its rows and towers vary from the recipe's own by its seed;
    // y: how tall it then builds, from 0, a flat cloud, to 1; zw: unused. For a
    // cumulus, x the share of its depth its spheres are sized for, y its class
    // (CUMULUS_*), z its depth from its base to its top and w its
    // widest turret's width, bench units.
    public float4 shape;

    // Where the bench frame's `pos` lies in the cloud's recipe.
    public float3 to_recipe(float3 pos)
    {
        float3 d = (pos - place.xyz) / place.w;
        return float3(turn.x * d.x - turn.y * d.z, d.y, turn.y * d.x + turn.x * d.z);
    }

    // Cumulus lifecycle stage in [0, 1]: 0 = growing/active, 0.5 = mature, 1 = decaying/passive.
    public float lifecycle()
    {
        uint code = seed.w & 0xffffu;
        return code == 0u ? 0.5 : float(code - 1u) / 65534.0;
    }
};

// Encodes lifecycle stage in [0, 1] into `CloudRecord.seed.w` (0 reserved for unset/neutral).
public uint encode_lifecycle(float stage)
{
    return 1u + uint(round(saturate(stage) * 65534.0));
}

// Kernels a thread to more elements than one row of a dispatch holds lay them out in
// rows of this many.
public static const uint THREAD_ROW = 1u << 16;

public uint thread_index(uint3 thread)
{
    return thread.y * THREAD_ROW + thread.x;
}
