// A cloud as the host places it, and the block of spheres it grows into
// (modes/cloud_spheres.slang): a cloud's sphere k is CLOUD_SPHERES_MAX times the
// cloud's index plus k wherever spheres are counted, and a block's unused places hold
// spheres of no radius.

module cloud_record;

// The most spheres the recipe grows: its two rows, its tower and every sphere grown
// on them.
public static const uint CLOUD_SPHERES_MAX = 128;
public static const uint NO_PARENT = 0xffffffff;

public struct CloudRecord
{
    // xyz: where the recipe's origin lies; w: lengths per recipe unit.
    public float4 place;
    // x, y: the cosine and the sine of its turn about the vertical; z: the air its two
    // parts keep between them, in recipe units, or zero for a cloud left whole.
    public float4 turn;
    // x: its seed.
    public uint4 seed;
};
