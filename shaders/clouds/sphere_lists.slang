// What the clouds' cascades (clouds/cascade_grid.slang) keep per brick, for those that
// read it: the spheres the light's read blends anywhere in the brick
// (modes/cloud_cascades.slang builds the lists).
//
// Importing this module declares the bricks' globals.

module sphere_lists;

import clouds.cascade_grid;
import common.constants;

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

// A ray's way through the bricks that hold spheres, in the order it meets them: every
// sphere that holds a point of a brick is in its list, so a sphere the ray enters
// within a brick's stretch of it is among that brick's. Empty bricks are stepped over
// as the largest empty brick of any cascade about the ray's point.
public struct BrickWalk
{
    float3 origin;
    float3 dir;
    // Where along the ray the walk has come, and where the ray leaves the box that
    // holds every sphere.
    float t;
    float end;
    uint steps;
    // The brick `next` last found: its list, and the stretch of the ray inside it.
    public uint first;
    public uint count;
    public float entry;
    public float exit;

    // More bricks than a ray crosses on its way out of the cascades.
    static const uint STEPS_MAX = 512;

    public __init(float3 from, float3 towards, float start)
    {
        origin = from;
        dir = towards;
        t = start;
        float3 far = (lerp(cascades.bounds_low.xyz, cascades.bounds_high.xyz, float3(towards > 0.0)) - from) / towards;
        end = FLOAT_MAX;
        for (uint axis = 0; axis < 3; axis++)
        {
            if (towards[axis] != 0.0)
                end = min(end, far[axis]);
        }
        steps = 0;
        first = 0;
        count = 0;
        entry = start;
        exit = start;
    }

    // Where the ray leaves `brick` of `cascade`.
    float leaves(int3 brick, uint cascade)
    {
        float edge = brick_edge(cascade);
        float3 far = (float3(brick) + float3(dir > 0.0)) * edge;
        float3 along = (far - origin) / dir;
        float least = FLOAT_MAX;
        for (uint axis = 0; axis < 3; axis++)
        {
            if (dir[axis] != 0.0)
                least = min(least, along[axis]);
        }
        return least;
    }

    // Moves on to the next brick with spheres; false once the ray has left the cascades.
    [mutating]
    public bool next()
    {
        for (; steps < STEPS_MAX && t < end; steps++)
        {
            // A point just inside the brick the ray enters at t.
            uint cascade = cascade_at(origin + t * dir);
            if (cascade == NO_CASCADE)
                return false;
            float3 pos = origin + (t + 1e-3 * brick_edge(cascade)) * dir;
            cascade = cascade_at(pos);
            if (cascade == NO_CASCADE)
                return false;
            int3 brick = brick_at(pos, cascade);
            uint slot = BRICK_VALUES * brick_slot(cascade, brick);
            uint held = cascade_bricks[slot + BRICK_COUNT];
            if (held > 0)
            {
                first = cascade_bricks[slot + BRICK_FIRST];
                count = held;
                entry = t;
                exit = max(leaves(brick, cascade), t);
                t = exit;
                steps++;
                return true;
            }
            // The largest brick about the point that holds no sphere either.
            for (uint coarser = cascade + 1; coarser < cascades.size.y; coarser++)
            {
                int3 outer = brick_at(pos, coarser);
                if (cascade_bricks[BRICK_VALUES * brick_slot(coarser, outer) + BRICK_COUNT] > 0)
                    break;
                cascade = coarser;
                brick = outer;
            }
            t = max(leaves(brick, cascade), t + 1e-3 * brick_edge(cascade));
        }
        return false;
    }
};
