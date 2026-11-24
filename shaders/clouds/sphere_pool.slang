// The clouds' spheres as each frame makes them (src/render/clouds/Spheres.zig): every
// cloud's block of the pool (clouds/cloud_record.slang), how many spheres each grew,
// its box, and per sphere where its cloud's billows may put its surface, which
// modes/cloud_spheres.slang's kernels fill.

module sphere_pool;

import clouds.cloud_record;
import common.constants;
import shared.uniforms;

public ConstantBuffer<SpherePoolUniforms> pool;
public StructuredBuffer<CloudRecord> cloud_records;
// Bench frame and units.
public StructuredBuffer<float4> cloud_spheres;
public StructuredBuffer<uint> cloud_sizes;
// Per cloud, the middle of its spheres' box, and in w half the box's diagonal.
public StructuredBuffer<float4> cloud_boxes;
// Per sphere, where its surface may lie once its cloud's billows displace it, as
// distances out from its own surface in bench units: x the least and y the most. A
// point nearer the centre than the least is inside the cloud whatever the billows
// do, and none of the sphere reaches a point past the most.
public StructuredBuffer<float2> sphere_bands;

// Whether the pool's place `index` holds a sphere.
public bool sphere_grown(uint index)
{
    uint cloud = index / CLOUD_SPHERES_MAX;
    return cloud < pool.counts.x && index % CLOUD_SPHERES_MAX < cloud_sizes[cloud];
}

// The tile of the sky's grid that holds `xz`.
public int2 sky_tile(float2 xz)
{
    return int2(floor((xz - pool.drift.xy) / pool.sky.x));
}

// In xyz the direction out of the cloud through `pos`, as far as the clouds' boxes
// tell, and in w how far along it that cloud's box may reach: from the middle of the
// box `pos` lies deepest in by the box's own size, among the clouds of its tile of the
// sky and the tiles about it, the sky's square being about `camera`, or among all the
// clouds the host placed. Up and no way where there is none.
public float4 cloud_outwards(float3 pos, float3 camera)
{
    int side = int(pool.counts.z);
    int2 tile = sky_tile(pos.xz) - sky_tile(camera.xz) + side / 2;
    uint candidates = side > 0 ? 9 : pool.counts.x;
    float4 out_of = float4(0.0, 1.0, 0.0, 0.0);
    float deepest = FLOAT_MAX;
    for (uint k = 0; k < candidates; k++)
    {
        uint cloud = k;
        if (side > 0)
        {
            int2 at = tile + int2(k % 3, k / 3) - 1;
            if (any(at < 0 || at >= side))
                continue;
            cloud = uint(at.x + side * at.y);
        }
        float4 box = cloud_boxes[cloud];
        float depth = distance(pos, box.xyz) / box.w;
        if (depth < deepest)
        {
            deepest = depth;
            out_of = float4(normalize(pos - box.xyz), max(box.w - distance(pos, box.xyz), 0.0));
        }
    }
    return out_of;
}
