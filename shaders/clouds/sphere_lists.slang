// What the clouds' cascades (clouds/cascade_grid.slang) keep per brick, for those that
// read it: the spheres the light's read blends anywhere in the brick
// (modes/cloud_cascades.slang builds the lists).
//
// Importing this module declares the bricks' globals.

module sphere_lists;

import clouds.cascade_grid;

// Per brick, BRICK_VALUES.
public StructuredBuffer<uint> cascade_bricks;
// Every brick's spheres, a cascade's in its own range of CascadeUniforms.size.z.
public StructuredBuffer<uint> cascade_lists;

// A brick's list of spheres: where it starts in `cascade_lists`, and how many it holds,
// by rising gap between the brick's centre and each sphere's surface.
public struct SphereList
{
    public uint first;
    public uint count;
    public float3 centre;
    // Half the brick's diagonal: no point of it lies farther from its centre.
    public float slack;

    // The list of the brick that holds `pos`, empty past the cascades. A brick with
    // none reads the next cascade out's, so that one the lists had no room for shows
    // as its coarser self.
    public __init(float3 pos)
    {
        first = 0;
        count = 0;
        centre = 0.0;
        slack = 0.0;
        for (uint cascade = cascade_at(pos); cascade < cascades.size.y && count == 0; cascade++)
        {
            int3 brick = brick_at(pos, cascade);
            uint slot = BRICK_VALUES * brick_slot(cascade, brick);
            first = cascade_bricks[slot + BRICK_FIRST];
            count = cascade_bricks[slot + BRICK_COUNT];
            centre = brick_centre(brick, cascade);
            slack = half_diagonal(cascade);
        }
    }

    // The gap from the nearest point of the brick to `sphere`'s surface, at least.
    public float gap_least(float4 sphere)
    {
        return distance(centre, sphere.xyz) - sphere.w - slack;
    }
};
