// The clouds' spheres as each frame makes them (src/render/clouds/Spheres.zig): every
// cloud's block of the pool (clouds/cloud_record.slang), how many spheres each grew,
// its box, and per sphere where its cloud's billows may put its surface, which
// modes/cloud_spheres.slang's kernels fill.

module sphere_pool;

import clouds.bench_frame;
import clouds.cloud_record;
import clouds.sphere_billows;
import common.constants;
import common.rng;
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
// In z and w: precomputed clustered wisp score (< 0 for non-tower spheres,
// WISP_SCORE_SHRED for a fractus shred's) and per-sphere wisp jitter in [0, 1],
// evaluated once during cloud growth.
public StructuredBuffer<float4> sphere_bands;
public static const float WISP_SCORE_SHRED = -2.0;
// For both fractus and attached wisps each slot is a tapered ribbon segment.
// cloud_spheres is its midpoint and a proxy radius for sphere lighting;
// bands.xy still bound it. parts.xyz is the half segment and towers.xyz
// the unit width axis. -parts.w packs half-float extinction in the low
// bits and either two fractus core weights or 1 + attached core strength.
// bands.w and towers.w pack width and thickness at both ends respectively.
// Each pair uses two half floats. All lengths are in bench units.
public static const float WISP_SCORE_RIBBON = -3.0;
public static const float RIBBON_SKIRT = 1.28;

public float ribbon_warp()
{
    return min(1.36 * bench.wisps_fine.z, 0.36 * bench.cumulus_fractus.z);
}

public float pack_ribbon_pair(float2 r)
{
    return asfloat(f32tof16(r.x) | (f32tof16(r.y) << 16));
}

public float2 unpack_ribbon_pair(float r)
{
    return float2(f16tof32(asuint(r) & 65535u), f16tof32(asuint(r) >> 16));
}

// Two 7-bit knot weights leave room to bias the upper word into
// 0x2000..0x5fff. The packed float stays positive and normal before
// store_ribbon applies the sign tag, even when both weights are zero.
public float pack_fractus_profile(float extinction, float2 weights)
{
    uint2 ends = uint2(round(saturate(weights) * 127.0));
    uint code = 0x2000u + (ends.x | (ends.y << 7));
    return asfloat(f32tof16(extinction) | (code << 16));
}

public float fractus_core_weight(float profile, float along)
{
    uint code = (asuint(profile) >> 16) - 0x2000u;
    return lerp(float(code & 127u), float(code >> 7), along) / 127.0;
}

// Per sphere of a cumulus sky (modes/cloud_spheres.slang's `cumulus`), bench units:
// x the length over which its updraft mixes in dry air; y how far it blends with its
// neighbours, none for a tower's; z the unit its billows or wisps are read in, as the recipe's are in a
// recipe unit; w its part, SPHERE_BASE or SPHERE_TOWER.
public StructuredBuffer<float4> sphere_parts;
// Per sphere of a cumulus's tower, its tower's: x the height of its foot, bench frame;
// y one over its height, per bench unit; z the draw, 0 to 1, its age is read from;
// w which of the cloud's towers it is, TOWER_*. A base's sphere has none.
public StructuredBuffer<float4> sphere_towers;
// A cumulus's towers: a column of its body, its first turret, over the middle, any
// other, and one out of a turret's side.
public static const float TOWER_BODY = 0.0;
public static const float TOWER_FIRST_TURRET = 1.0;
public static const float TOWER_TURRET = 2.0;
public static const float TOWER_SIDE_TURRET = 3.0;
// Per cloud of a cumulus sky: x its base's height, bench frame; y the share of the
// adiabatic liquid water at its base; z its droplets per cubic metre; w the liquid
// water a metre of rise condenses, kg/m^3/m.
public StructuredBuffer<float4> cloud_profiles;

public static const float SPHERE_TOWER = 1.0;
public static const float SPHERE_BASE = 2.0;
// SkyShapes' `cumulus` in src/render/scene.zig.
static const float SKY_CUMULUS = 2.0;
// The classes of cumulus, as SpherePoolUniforms' `classes` holds them.
public static const uint CUMULUS_CLASSES = 3;
// A cumulus's turrets at most: SpherePoolUniforms' congestus's most.
public static const uint CUMULUS_TURRETS_MAX = 10;
// The quadratic smooth minimum of two distances lies below the lesser by a quarter of
// its width at most.
public static const float MIX_REACH = 0.25;

// How far a cumulus base's edge fades: the coarsest billows' trough to crest on a
// cloud of the recipe's size, alike on every cloud.
public float base_fringe()
{
    return 2.0 * billow_scales.scales[0].x * pool.sky.z;
}

// Adds `value` to `weighed` at the Gaussian weight of `apart`, its squared distance
// in the Gaussian's widths, taken against the least of them so far, `least`, so
// that none underflows; the weights' sum goes in w with `value.w` one.
public void weigh_gaussian(inout float least, inout float4 weighed, float apart, float4 value)
{
    if (apart < least)
    {
        weighed *= exp(apart - least);
        least = apart;
    }
    weighed += exp(least - apart) * value;
}

// How far a cumulus base sphere of part `part` fades about its billowed surface: with
// `cumulus_density.y` its own coarsest billows' trough to crest, else `base_fringe`.
public float sphere_fringe(float4 part)
{
    return bench.cumulus_density.y != 0.0 ? 2.0 * billow_scales.scales[0].x * part.z * billow_deepening(part.z) : base_fringe();
}

// How far a cumulus's sphere of part `part` reaches past its surface beyond its
// billows or wisps: its blend, and a base's half its fringe.
public float part_reach(float4 part)
{
    return MIX_REACH * part.y + (part.w == SPHERE_BASE ? 0.5 * sphere_fringe(part) : 0.0);
}

// How far a cumulus sky's wisps push a cloud's edge at most, either way
// (modes/cloud_bricks.slang): their depth, none for other skies.
public float wisps_move()
{
    return sky_cumulus() ? bench.wisps.x : 0.0;
}

// How much of a cumulus sky's wisps reach `above` bench units over the base of a
// cloud `depth` deep: whole at the base, falling to none at their height, a share of
// the cloud's depth, by their falloff's power.
public float wisp_share(float above, float depth)
{
    float height = bench.wisps.z * depth;
    float base_w = height > 0.0 ? pow(saturate(1.0 - above / height), bench.wisps.w) : 0.0;
    if ((bench.options.z & CLOUD_BENCH_CUMULUS_CANOPY) == 0)
        base_w *= lerp(0.22, 0.72, saturate(depth / 95.0));
    return base_w;
}

// What a cumulus sky's wisps' noise is scaled by at most where it pushes the edge of
// the pool's sphere `index`, of part `part`: their depth by their share as low as any
// edge of the sphere may lie, past its billows or a base's wisps, its blend, a base's
// half fringe and the push itself; none above the wisps' height.
public float sphere_wisps_move(uint index, float4 part)
{
    float depth = wisps_move();
    if (depth <= 0.0 || part.w < 0.0)
        return 0.0;
    float4 sphere = cloud_spheres[index];
    uint cloud = index / CLOUD_SPHERES_MAX;
    // A scale moves a surface out by twice its amplitude and the lean's share more
    // at most (clouds/sphere_billows.slang's `billow_shift`).
    float billows = (2.0 + billow_scales.stretch.w) * part.z * wisp_reach(0, cloud_records[cloud].seed.z, billow_deepening(part.z));
    float below = billows + part_reach(part) + depth * billow_scales.wisps.y;
    return depth * wisp_share(sphere.y - sphere.w - below - cloud_profiles[cloud].x, cloud_records[cloud].shape.z);
}

// How far the flow that carries a cumulus sky's clouds' margins moves a point at the
// most, of how far a flow of unit strength would: its eddies turn the way and their
// octaves do not add up, and one in a hundred points is carried farther, measured
// (docs/research/20261127-light-network.md), and held to this.
public static const float CARRY_MOST = 1.2;

// How far the flow and its wind carry a cumulus sky's cloud at most
// (modes/cloud_bricks.slang's `advected`).
public float advection_reach()
{
    return sky_cumulus() ? CARRY_MOST * bench.advection.x + bench.advection_edges.y : 0.0;
}

// Smooth 3D value noise on a unit lattice for spatially clustered sphere attributes.
float sphere_cluster_noise_3d(float3 p, uint seed)
{
    float3 cell = floor(p);
    float3 f = p - cell;
    f = f * f * (3.0 - 2.0 * f);
    float c[8];
    for (uint k = 0; k < 8; k++)
    {
        int3 corner = int3(cell) + int3(int(k & 1u), int((k >> 1u) & 1u), int((k >> 2u) & 1u));
        uint h = pcg4d(uint4(uint(corner.x), uint(corner.y), uint(corner.z), seed ^ 0x9e3779b9u)).x;
        c[k] = hash_unit(h);
    }
    float x00 = lerp(c[0], c[1], f.x);
    float x10 = lerp(c[2], c[3], f.x);
    float x01 = lerp(c[4], c[5], f.x);
    float x11 = lerp(c[6], c[7], f.x);
    return lerp(lerp(x00, x10, f.y), lerp(x01, x11, f.y), f.z);
}

// Fast rational approximation of the standard normal inverse CDF for p in (0, 1).
float normal_quantile(float p)
{
    float q = clamp(p, 1e-4, 1.0 - 1e-4);
    float s = q < 0.5 ? -1.0 : 1.0;
    float r = q < 0.5 ? q : 1.0 - q;
    float t = sqrt(-2.0 * log(r));
    float z = t - (2.30753 + 0.27061 * t) / (1.0 + 0.99229 * t + 0.04481 * t * t);
    return s * z;
}

// Precomputes a sphere's spatially clustered wisp score (x, < 0 for non-tower spheres)
// and per-sphere jitter (y) in the cloud's recipe frame during `grow`, modulated by the
// cloud's lifecycle stage (growing clouds stay crisp; decaying clouds fray heavily).
public float2 sphere_wisp_attrs(float3 local, uint sphere_in_cloud, uint seed, bool is_tower, float stage = 0.5)
{
    if (!is_tower)
        return float2(-1.0, 0.0);
    uint4 drawn = pcg4d(uint4(sphere_in_cloud, seed, 0, 0));
    // Smooth 3D field in recipe space (~2.2 recipe-unit patches) blended with light
    // per-sphere jitter so nearby spheres wisp together with organic edges.
    float field = sphere_cluster_noise_3d(local * 0.45, seed);
    float stage_shift = lerp(-0.14, 0.20, saturate(stage));
    float score = clamp(0.82 * field + 0.18 * hash_unit(drawn.z) + stage_shift, 0.0, 1.0);
    float amp = saturate(hash_unit(drawn.w) * lerp(0.55, 1.25, saturate(stage)));
    return float2(score, amp);
}

// Score threshold matching the requested wisp share `share` in (0, 1).
public float sphere_wisp_threshold(float share)
{
    // Exact std of 0.82 * smoothstep3D(U[0,1]) + 0.18 * U[0,1] is ~0.1602 around 0.5.
    return 0.5 + 0.1602 * normal_quantile(1.0 - share);
}

// Evaluates a sphere's wisp share directly from its precomputed `sphere_bands` entry
// using a caller-computed `threshold` (`sphere_wisp_threshold(share)`).
public float sphere_wisp_from_band(float4 band_data, float share, float threshold)
{
    if (share <= 0.0 || band_data.z < 0.0)
        return 0.0;
    if (share >= 1.0)
        return bench.cumulus_density.w * band_data.w;
    if (band_data.z <= threshold)
        return 0.0;
    float edge_ramp = saturate((band_data.z - threshold) / 0.14);
    return bench.cumulus_density.w * lerp(0.35, 1.0, edge_ramp) * lerp(0.65, 1.0, band_data.w);
}

// How much of a cumulus sky's wisps' push the pool's sphere `index` takes past its
// billows, on its own: spatially clustered across neighbouring spheres in the cloud's
// recipe frame (evaporating/aging flank patches rather than uniform salt-and-pepper),
// matching the requested share `cumulus_density.z` (default 25%).
public float sphere_wisp(uint index)
{
    float share = bench.cumulus_density.z;
    if (share <= 0.0)
        return 0.0;
    float4 band_data = sphere_bands[index];
    if (band_data.z < 0.0)
        return 0.0;
    if (share >= 1.0)
        return bench.cumulus_density.w * band_data.w;
    return sphere_wisp_from_band(band_data, share, sphere_wisp_threshold(share));
}

// The band of the pool's sphere `index` widened by as far as the wisps push its edge in
// and out, their noise spanning `noise` (`billow_scales.wisps.xy` at most) scaled by
// `pushed` (`sphere_wisps_move` at most), and the flow carries it, which the bricks
// and the spheres' lists hold: the flow leaves alone what lies deeper than it
// reaches. The band itself also holds the billows and shapes the sphere light, which
// the wisps leave alone. A sphere that takes wisps of its own lends them as far as
// its whole push reaches (modes/cloud_bricks.slang's `spheres_wisp`).
public float2 wisped_band_of(float4 band_data, float pushed, float2 noise, float share, float threshold, float resolved = 1.0)
{
    float2 own = wisps_move() * resolved * sphere_wisp_from_band(band_data, share, threshold) * billow_scales.wisps.xy;
    float2 band = band_data.xy + float2(min(pushed * resolved * noise.x, own.x), max(pushed * resolved * noise.y, own.y));
    float carried = advection_reach();
    return carried > 0.0 ? float2(min(band.x, -bench.advection_edges.x), band.y + carried) : band;
}

public float2 wisped_band(uint index, float pushed, float2 noise)
{
    float share = bench.cumulus_density.z;
    float threshold = (share > 0.0 && share < 1.0) ? sphere_wisp_threshold(share) : 0.0;
    return wisped_band_of(sphere_bands[index], pushed, noise, share, threshold);
}

// Whether the clouds are a sky of cumulus.
public bool sky_cumulus()
{
    return pool.counts.z > 0 && pool.cover.w == SKY_CUMULUS;
}

// The extinction per metre `dz` metres above the base of a cumulus whose updraft
// mixes over `dilution` metres, of `profile` (`cloud_profiles`): scene.zig's
// `Cumulus.extinction`, averaged over parcels whose condensation levels spread
// logistically by `softness` metres about the base. A parcel is cloud or clear air,
// so its extinction, max(dz, 0)^(2/3), is what averages: the softplus of 2/3 the
// spread, to the 2/3, keeps that mean's powers at both ends and lies within 15% of it.
public float cumulus_extinction(float dz, float dilution, float4 profile, float softness)
{
    const float water_density = 1000.0;
    float k = 2.0 * PI * pow(profile.z, 1.0 / 3.0) * pow(3.0 / (4.0 * PI * water_density), 2.0 / 3.0);
    float scale = 2.0 / 3.0 * softness;
    dz = max(dz, 0.0) + (scale > 0.0 ? scale * log(1.0 + exp(-abs(dz) / scale)) : 0.0);
    return k * pow(profile.w * dz, 2.0 / 3.0) * profile.y / (1.0 + dz / dilution);
}

// Coarse proxy sphere range reserved at the top of each cumulus cloud's block for
// far coarse cascades (`cascade >= COARSE_CASCADE_START`, voxel >= 128 m, 32+ km away):
// up to 64 tight proxy spheres replace 448 fine spheres in 1 km - 4 km coarse bricks
// while keeping cascades 0-3 (0-32 km) at full fine-sphere fidelity.
public static const uint COARSE_SPHERES_MAX = 64;
public static const uint COARSE_SPHERE_BASE = CLOUD_SPHERES_MAX - COARSE_SPHERES_MAX;
public static const uint COARSE_CASCADE_START = 4;

// Fine sphere count stored in the low 16 bits of `cloud_sizes[cloud]`.
public uint cloud_fine_size(uint cloud)
{
    return cloud_sizes[cloud] & 0xffffu;
}

// Coarse proxy sphere count stored in the high 16 bits of `cloud_sizes[cloud]`.
public uint cloud_coarse_size(uint cloud)
{
    return cloud_sizes[cloud] >> 16;
}

// Whether the pool's place `index` holds a fine sphere.
public bool sphere_grown(uint index)
{
    uint cloud = index / CLOUD_SPHERES_MAX;
    return cloud < pool.counts.x && index % CLOUD_SPHERES_MAX < cloud_fine_size(cloud);
}

// Returns whether the pool's place `index` participates in brick lists/marking, and
// the cascade range `[c_first, c_end)` it covers (`cascade_count` = `bricks.size.y`).
// Cumulus clouds with coarse proxies bin fine spheres into `[0, COARSE_CASCADE_START)`
// and coarse proxy spheres into `[COARSE_CASCADE_START, cascade_count)`.
public bool sphere_brick_cascades(uint index, uint cascade_count, out uint c_first, out uint c_end)
{
    c_first = 0;
    c_end = 0;
    uint cloud = index / CLOUD_SPHERES_MAX;
    if (cloud >= pool.counts.x)
        return false;
    uint packed = cloud_sizes[cloud];
    uint fine = packed & 0xffffu;
    uint coarse = packed >> 16;
    uint slot = index % CLOUD_SPHERES_MAX;
    if (slot < fine)
    {
        c_first = 0;
        c_end = coarse > 0 ? min(COARSE_CASCADE_START, cascade_count) : cascade_count;
        return c_first < c_end;
    }
    if (coarse > 0 && slot >= COARSE_SPHERE_BASE && slot < COARSE_SPHERE_BASE + coarse)
    {
        c_first = COARSE_CASCADE_START;
        c_end = cascade_count;
        return c_first < c_end;
    }
    return false;
}

// The tile of the sky's grid that holds `xz`.
public int2 sky_tile(float2 xz)
{
    return int2(floor((xz - pool.drift.xy) / pool.sky.x));
}

// Both grids wrap world tiles the same way, including negative coordinates.
uint wrapped_tile(int2 tile, uint side)
{
    // Remainders of unsigned values alone: a negative tile's counted from -1 down.
    uint2 from_zero = uint2(select(tile < 0, -1 - tile, tile)) % side;
    uint2 wrapped = select(tile < 0, side - 1 - from_zero, from_zero);
    return wrapped.x + side * wrapped.y;
}

// A separate, toroidally indexed sky for the horizon. Its stride matches
// Spheres.zig. The header holds base height, peak density and lobe count.
// Each lobe stores centre xz, horizontal radius and height above the base.
public static const uint DISTANT_STRIDE = 9;
public StructuredBuffer<float4> distant_mounds;

public uint distant_start(int2 tile)
{
    return wrapped_tile(tile, uint(pool.drift.w)) * DISTANT_STRIDE;
}

public float near_radius()
{
    return pool.footprint.y;
}

// The pool's block of the cloud of the sky's `tile`: its place on the grid modulo the
// square's side, which it keeps while it lies in the square about the camera.
public uint sky_block(int2 tile)
{
    return wrapped_tile(tile, pool.counts.z);
}

// In xyz the direction out of the cloud through `pos`, as far as the clouds' boxes
// tell, and in w how far along it that cloud's box may reach: from the middle of the
// box `pos` lies deepest in by the box's own size, among the clouds of its tile of the
// sky and the tiles a cloud may reach it from, the sky's square being about `camera`, or among all the
// clouds the host placed. Up and no way where there is none.
public float4 cloud_outwards(float3 pos, float3 camera)
{
    int side = int(pool.counts.z);
    int2 low = sky_tile(camera.xz) - side / 2;
    int2 tile = sky_tile(pos.xz);
    int reach = int(pool.sky.w);
    uint span = uint(2 * reach + 1);
    uint candidates = side > 0 ? span * span : pool.counts.x;
    float4 out_of = float4(0.0, 1.0, 0.0, 0.0);
    float deepest = FLOAT_MAX;
    for (uint k = 0; k < candidates; k++)
    {
        uint cloud = k;
        if (side > 0)
        {
            int2 at = tile + int2(k % span, k / span) - reach;
            if (any(at < low || at >= low + side))
                continue;
            cloud = sky_block(at);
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
