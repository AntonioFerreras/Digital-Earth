// The cloud bench's frame (src/render/CloudBench.zig): positions in bench units about
// an origin on the planet's surface, its axes the planet-centred frame's; the sky's
// table by direction; and how a march paces its steps.
//
// Importing this module declares the bench's uniforms next to those of
// shared/bindings.slang.

module bench_frame;

import atmosphere.phase;
import common.constants;
import shared.bindings;
import shared.uniforms;

public ConstantBuffer<CloudBenchUniforms> bench;

// The bench frame's position of `world`, planet-centred metres.
// The transport extinction at unit density, per bench unit: the cloud's in a medium
// rescaled so that a forward scatter counts as none, which the sphere light's solve
// takes the whole cloud to have.
public float graph_transport()
{
    return (1.0 - cloud_phase_mean_cosine(true)) * bench.medium.x * bench.origin.w;
}

public float3 to_bench(float3 world)
{
    return (world - bench.origin.xyz) / bench.origin.w;
}

// Along an axis a ray moves less than this fraction of its length, it is taken not to
// cross cells: such a ray's steps along it are far longer than any cell, and their
// crossing distances would exceed what floats resolve, so that a walk never finishes.
static const float PARALLEL_COMPONENT = 1e-8;

public bool3 crosses(float3 dir)
{
    return abs(dir) >= PARALLEL_COMPONENT;
}

// 1 / dir, finite: shader float division by zero need not give infinity, and axis
// rays (a sun on the horizon) have zero components.
public float3 safe_inverse(float3 dir)
{
    return 1.0 / select(crosses(dir), dir, float3(1e-30));
}

// The sky's table (modes/cloud_bench_sky.slang): radiance by direction about +Y, the
// vertical at the cloud, in Hillaire's latitude mapping, which spends texels near the
// horizon.
public static const uint2 BENCH_SKY_SIZE = uint2(256, 128);

public float2 sky_uv(float3 dir)
{
    float elevation = asin(clamp(dir.y, -1.0, 1.0));
    float v = 0.5 + 0.5 * sign(elevation) * sqrt(abs(elevation) / (0.5 * PI));
    return float2(atan2(dir.z, dir.x) / (2.0 * PI) + 0.5, v);
}

public float3 sky_direction(float2 uv)
{
    float signed_v = 2.0 * uv.y - 1.0;
    float elevation = sign(signed_v) * signed_v * signed_v * 0.5 * PI;
    float azimuth = (uv.x - 0.5) * 2.0 * PI;
    return float3(cos(elevation) * cos(azimuth), sin(elevation), cos(elevation) * sin(azimuth));
}

// A step's optical depth at most, by its medium's majorant, where the march has
// attenuated by none.
public static const float STEP_MAJORANT_DEPTH = 0.25;

// Steps over `span` under extinction majorant `majorant`: `count` of `length` each, of
// at least `step` and at most `step_max`, longer where the majorant optical depth a
// step stays below STEP_MAJORANT_DEPTH times 1 + `depth`, the optical depth already
// marched, and `scale` times as many. Thin cloud takes few, and so does a march deep
// into cloud, whose light falls as exp(-depth) so that an error in it counts the less.
public void march_steps(float span, float majorant, float step, float step_max, float depth, float scale, out uint count, out float length)
{
    count = uint(ceil(scale * span / clamp(STEP_MAJORANT_DEPTH * (1.0 + depth) / majorant, step, step_max)));
    length = span / float(count);
}
