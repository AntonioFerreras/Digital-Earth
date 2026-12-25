// Cascaded 3D probes of the clouds' sky and ground lighting (modes/cloud_bench_sky.slang's
// `bake_sky_probes`), holding per probe and SKY_NODES direction two non-negative luminances
// in `rg16f`: clear sky U (.x) and cloud-lit sky V (.y), including scattered light from ice.
// Stored in a single 3D texture laid out as
// (SKY_PROBE_XZ * SKY_NODES, SKY_PROBE_Y * cascades, SKY_PROBE_XZ) so hardware trilinear
// filtering interpolates spatially with zero bleeding across nodes or cascades.

module sky_probes;

import clouds.bench_frame;
import clouds.brick_map;
import common.constants;
import shared.bindings;
import shared.uniforms;

// Bound the gain near twilight where a clear-sky reference can be nearly black.
public float probe_gain(float2 uv)
{
    return uv.x > 1e-7 ? clamp(uv.y / uv.x, 0.0, 8.0) : 1.0;
}

public static const uint SKY_PROBE_XZ = 16;
public static const uint SKY_PROBE_Y = 4;
// 64 rays per probe (one full 64-thread workgroup): 60 grid-weighted rays (38 grid nodes +
// 16 extra ground rays + 6 extra upper-sky rays) plus 4 sun-aureole ring rays.
public static const uint SKY_PROBE_RAYS = 64;
public static const uint SKY_PROBE_GRID_RAYS = 60;

public Texture3D<float2> bench_sky_probes;

// Vertical span (bench units) covered by cascade `cascade`'s probes: the cloud band
// clamped into the cascade's vertical box, falling back to the box itself when empty.
public float2 sky_probe_y_bounds(uint cascade)
{
    float edge = brick_edge(cascade);
    float box_low = bricks.corners[cascade].y;
    float box_high = box_low + edge * float(bricks.extent.y);
    float2 band = float2(sun_shadow_band[0], sun_shadow_band[1]);
    if (band.x < band.y)
    {
        float pad = 0.5 * edge;
        float lo = clamp(band.x - pad, box_low, box_high);
        float hi = clamp(band.y + pad, box_low, box_high);
        if (hi - lo >= 1.0)
            return float2(lo, hi);
    }
    return float2(box_low, box_high);
}

// Bench-frame position of probe `cell` in `cascade`.
public float3 sky_probe_bench_pos(uint cascade, uint3 cell)
{
    float edge = brick_edge(cascade);
    float size_xz = edge * float(bricks.extent.x);
    float2 y_bounds = sky_probe_y_bounds(cascade);
    float3 frac = float3(cell) / float3(float(SKY_PROBE_XZ - 1), float(SKY_PROBE_Y - 1), float(SKY_PROBE_XZ - 1));
    return float3(
        bricks.corners[cascade].x + frac.x * size_xz,
        lerp(y_bounds.x, y_bounds.y, frac.y),
        bricks.corners[cascade].z + frac.z * size_xz
    );
}

// Orthonormal local tangent frame at `world` (planet-centred metres) aligned to local
// planet up and the horizontal projection of `sun`, so probe rays keep their horizon
// and ground-bounce angles level anywhere on the curved Earth.
public struct SkyProbeFrame
{
    public float3 up;
    public float3 under;
    public float3 side;
    public float3 sun_local;

    public __init(float3 world, float3 sun)
    {
        up = normalize(world);
        float mu_s = dot(up, sun);
        float3 horiz = sun - mu_s * up;
        under = dot(horiz, horiz) > 1e-10
            ? normalize(horiz)
            : (abs(up.x) < 0.9 ? normalize(float3(1.0, 0.0, 0.0) - up.x * up)
                               : normalize(float3(0.0, 0.0, 1.0) - up.z * up));
        side = cross(up, under);
        sun_local = float3(sqrt(saturate(1.0 - mu_s * mu_s)), mu_s, 0.0);
    }

    public float3 to_world(float3 dir_local)
    {
        return dir_local.x * under + dir_local.y * up - dir_local.z * side;
    }
};

// Direction at height `y` and fractional azimuthal `turn` (in [0, SKY_NODE_TURNS))
// measured from the sun's horizontal bearing, matching `sky_node_weights`.
public float3 sky_grid_direction(float y, float turn, float3 sun)
{
    float2 under = any(sun.xz != 0.0) ? normalize(sun.xz) : float2(1.0, 0.0);
    float r = sqrt(saturate(1.0 - y * y));
    float angle = turn * (2.0 * PI / float(SKY_NODE_TURNS));
    float c = cos(angle);
    float s = sin(angle);
    return float3(r * (c * under.x + s * under.y), y, r * (c * under.y - s * under.x));
}

// Direction for sun-aureole ring `ring` (0..SKY_SUN_NODES - 1), tilted upward in the
// sun-vertical plane so that for any sun above the horizon it stays above the ground.
public float3 sky_sun_ring_direction(uint ring, float3 sun)
{
    float angle = SKY_SUN_DEGREES[ring] * (PI / 180.0);
    float3 up_plane = abs(sun.y) < 0.999 ? normalize(float3(0.0, 1.0, 0.0) - sun.y * sun) : float3(1.0, 0.0, 0.0);
    return normalize(cos(angle) * sun + sin(angle) * up_plane);
}

// Direction and ground-shadow angular footprint (radians) of probe ray `index` (0..63).
public float3 sky_probe_ray(uint index, float3 sun, out float footprint_angle)
{
    footprint_angle = 0.0;
    if (index < 36)
    {
        uint height = 1 + index / SKY_NODE_TURNS;
        uint turn = index % SKY_NODE_TURNS;
        float y = SKY_NODE_HEIGHT[height];
        if (y < -0.1)
            footprint_angle = 0.45;
        else if (y < 0.0)
            footprint_angle = 0.25;
        return sky_grid_direction(y, float(turn), sun);
    }
    if (index == 36)
    {
        footprint_angle = 0.55;
        return float3(0.0, -1.0, 0.0);
    }
    if (index == 37)
        return float3(0.0, 1.0, 0.0);
    if (index < 44)
    {
        footprint_angle = 0.50;
        return sky_grid_direction(-0.60, float(index - 38) + 0.5, sun);
    }
    if (index < 50)
    {
        footprint_angle = 0.35;
        return sky_grid_direction(-0.15, float(index - 44) + 0.5, sun);
    }
    if (index < 56)
        return sky_grid_direction(0.20, float(index - 50) + 0.5, sun);
    if (index < 60)
    {
        footprint_angle = 0.55;
        return sky_grid_direction(-0.82, (float(index - 56) + 0.5) * (float(SKY_NODE_TURNS) / 4.0), sun);
    }
    return sky_sun_ring_direction(index - SKY_PROBE_GRID_RAYS, sun);
}

// Precomputed coordinates for reading all SKY_NODES at a cloud point `pos`, with smooth
// blending across the outer 12% margin of `cascade` into `cascade + 1`.
public struct SkyProbeLookup
{
    float3 uvw0;
    float3 uvw1;
    public float blend;

    static float3 cascade_uvw_band(float3 pos, uint cascade, float2 band, out float3 frac)
    {
        float edge = brick_edge(cascade);
        float size_xz = edge * float(bricks.extent.x);
        float box_low = bricks.corners[cascade].y;
        float box_high = box_low + edge * float(bricks.extent.y);
        float2 y_bounds = float2(box_low, box_high);
        if (band.x < band.y)
        {
            float pad = 0.5 * edge;
            float lo = clamp(band.x - pad, box_low, box_high);
            float hi = clamp(band.y + pad, box_low, box_high);
            if (hi - lo >= 1.0)
                y_bounds = float2(lo, hi);
        }
        frac = float3(
            saturate((pos.x - bricks.corners[cascade].x) / size_xz),
            saturate((pos.y - y_bounds.x) / max(y_bounds.y - y_bounds.x, 1e-4)),
            saturate((pos.z - bricks.corners[cascade].z) / size_xz)
        );
        return float3(
            (0.5 + frac.x * float(SKY_PROBE_XZ - 1)) * (1.0 / float(SKY_PROBE_XZ * SKY_NODES)),
            (float(cascade * SKY_PROBE_Y) + 0.5 + frac.y * float(SKY_PROBE_Y - 1)) * (1.0 / float(SKY_PROBE_Y * bricks.size.y)),
            (0.5 + frac.z * float(SKY_PROBE_XZ - 1)) * (1.0 / float(SKY_PROBE_XZ))
        );
    }

    public __init()
    {
        uvw0 = 0.0;
        uvw1 = 0.0;
        blend = 0.0;
    }

    public __init(float3 pos, uint cascade, float2 band)
    {
        uint last = bricks.size.y - 1;
        uint c0 = min(cascade, last);
        float3 frac0;
        uvw0 = cascade_uvw_band(pos, c0, band, frac0);
        float edge_dist = min(min(frac0.x, 1.0 - frac0.x), min(frac0.z, 1.0 - frac0.z));
        blend = c0 < last ? saturate((0.12 - edge_dist) * (1.0 / 0.12)) : 0.0;
        if (blend > 0.0)
        {
            float3 unused;
            uvw1 = cascade_uvw_band(pos, c0 + 1, band, unused);
        }
        else
            uvw1 = uvw0;
    }

    public __init(float3 pos, uint cascade)
    {
        this = SkyProbeLookup(pos, cascade, float2(sun_shadow_band[0], sun_shadow_band[1]));
    }

    public float2 node_luminance_unblended(uint node)
    {
        return bench_sky_probes.SampleLevel(linear_clamp, float3(uvw0.x + float(node) * (1.0 / float(SKY_NODES)), uvw0.y, uvw0.z), 0.0);
    }

    // Returns (unshadowed_luminance, shadowed_luminance) for `node`.
    public float2 node_luminance(uint node)
    {
        float u_offset = float(node) * (1.0 / float(SKY_NODES));
        float2 uv0 = bench_sky_probes.SampleLevel(linear_clamp, float3(uvw0.x + u_offset, uvw0.y, uvw0.z), 0.0);
        if (blend > 0.0)
        {
            float2 uv1 = bench_sky_probes.SampleLevel(linear_clamp, float3(uvw1.x + u_offset, uvw1.y, uvw1.z), 0.0);
            return lerp(uv0, uv1, blend);
        }
        return uv0;
    }
};
