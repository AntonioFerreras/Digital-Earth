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
public static const float ICE_DEPTH_M = 1400.0;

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

// Camera position in bench units, subtracted from `bench.origin` on host in f64.
public float3 camera_bench()
{
    return bench.exposure.yzw;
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

// The sky as the view network's light takes it: its radiance at nodes, between which it
// is linear in a direction's height and in its turn about the vertical from under the
// sun, plus nodes in the angle from the sun, linear between them, for the glow about a
// low sun. The heights are finest about the horizon, where a low sun's sky changes
// fastest (docs/research/20261127-light-network.md, "The view network's sky").
public static const uint SKY_NODE_HEIGHTS = 8;
public static const float SKY_NODE_HEIGHT[SKY_NODE_HEIGHTS] = { -1.0, -0.25, -0.05, 0.0, 0.1, 0.3, 0.6, 1.0 };
public static const uint SKY_NODE_TURNS = 6;
// The sun's nodes at the first four angles; the last bounds the outermost's reach.
public static const uint SKY_SUN_NODES = 4;
public static const float SKY_SUN_DEGREES[SKY_SUN_NODES + 1] = { 0.0, 3.0, 8.0, 20.0, 40.0 };
// A node to each turn at every height between the poles, one at each pole, the lower
// first, then the sun's from its middle out.
public static const uint SKY_GRID_NODES = (SKY_NODE_HEIGHTS - 2) * SKY_NODE_TURNS + 2;
public static const uint SKY_NODES = SKY_GRID_NODES + SKY_SUN_NODES;
// The nodes a direction is weighed between: four of the grid, a pole's repeated, and two
// of the sun's, the outer weighing nothing past the last.
public static const uint SKY_NODE_REACH = 6;

// Pre-baked clear-sky node table indexed by (local sun zenith cosine, altitude) with one
// array layer per sky node (`bake_sky_table` in modes/cloud_bench_sky.slang). Signed-sqrt
// spacing in mu_s concentrates texels across twilight and sunset; quadratic spacing in
// altitude concentrates texels in the cloud layer.
public static const uint SKY_TABLE_MU = 64;
public static const uint SKY_TABLE_ALT = 6;
public static const float SKY_TABLE_MU_MIN = -0.15;
public static const float SKY_TABLE_ALT_MAX = 16000.0;

public Texture2DArray<float4> bench_sky_nodes_table;

public float2 sky_table_params(uint mu_idx, uint alt_idx)
{
    float s_min = -sqrt(-SKY_TABLE_MU_MIN);
    float s = lerp(s_min, 1.0, float(mu_idx) / float(SKY_TABLE_MU - 1));
    float mu_s = s * abs(s);
    float v = float(alt_idx) / float(SKY_TABLE_ALT - 1);
    float alt_m = SKY_TABLE_ALT_MAX * v * v;
    return float2(mu_s, alt_m);
}

public float2 sky_table_uv(float mu_s, float alt_m)
{
    float s_min = -sqrt(-SKY_TABLE_MU_MIN);
    float s = (mu_s < 0.0 ? -1.0 : 1.0) * sqrt(abs(mu_s));
    float u = saturate((s - s_min) / (1.0 - s_min));
    float v = sqrt(saturate(alt_m / SKY_TABLE_ALT_MAX));
    return float2(
        (0.5 + u * float(SKY_TABLE_MU - 1)) / float(SKY_TABLE_MU),
        (0.5 + v * float(SKY_TABLE_ALT - 1)) / float(SKY_TABLE_ALT)
    );
}

uint sky_grid_node(uint height, uint turn)
{
    if (height == 0)
        return SKY_GRID_NODES - 2;
    if (height == SKY_NODE_HEIGHTS - 1)
        return SKY_GRID_NODES - 1;
    return (height - 1) * SKY_NODE_TURNS + turn;
}

// The nodes about a direction and the weights that take their radiances to its.
public struct SkyNodeWeights
{
    public uint nodes[SKY_NODE_REACH];
    public float weights[SKY_NODE_REACH];
}

public SkyNodeWeights sky_node_weights(float3 dir, float3 sun)
{
    uint height = 0;
    while (height + 2 < SKY_NODE_HEIGHTS && dir.y > SKY_NODE_HEIGHT[height + 1])
        height++;
    float up = saturate((dir.y - SKY_NODE_HEIGHT[height]) / (SKY_NODE_HEIGHT[height + 1] - SKY_NODE_HEIGHT[height]));
    // A sun overhead has no side to turn from, and its sky none to tell.
    float2 under = any(sun.xz != 0.0) ? normalize(sun.xz) : float2(1.0, 0.0);
    float turns = frac(atan2(dir.x * under.y - dir.z * under.x, dir.x * under.x + dir.z * under.y) / (2.0 * PI)) * float(SKY_NODE_TURNS);
    uint turn = min(uint(turns), SKY_NODE_TURNS - 1);
    float on = turns - float(turn);
    uint next = (turn + 1) % SKY_NODE_TURNS;
    SkyNodeWeights out;
    out.nodes[0] = sky_grid_node(height, turn);
    out.nodes[1] = sky_grid_node(height, next);
    out.nodes[2] = sky_grid_node(height + 1, turn);
    out.nodes[3] = sky_grid_node(height + 1, next);
    out.weights[0] = (1.0 - up) * (1.0 - on);
    out.weights[1] = (1.0 - up) * on;
    out.weights[2] = up * (1.0 - on);
    out.weights[3] = up * on;
    float degrees = acos(clamp(dot(dir, sun), -1.0, 1.0)) * 180.0 / PI;
    uint ring = 0;
    while (ring + 1 < SKY_SUN_NODES && degrees > SKY_SUN_DEGREES[ring + 1])
        ring++;
    float out_of = saturate((degrees - SKY_SUN_DEGREES[ring]) / (SKY_SUN_DEGREES[ring + 1] - SKY_SUN_DEGREES[ring]));
    out.nodes[4] = SKY_GRID_NODES + ring;
    out.nodes[5] = SKY_GRID_NODES + min(ring + 1, SKY_SUN_NODES - 1);
    out.weights[4] = 1.0 - out_of;
    out.weights[5] = ring + 1 < SKY_SUN_NODES ? out_of : 0.0;
    return out;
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
