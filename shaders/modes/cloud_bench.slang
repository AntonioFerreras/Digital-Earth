// The cloud bench (src/render/CloudBench.zig): clouds lit by the sun and the sky
// (modes/cloud_bench_sky.slang), read from the bricks of voxels each frame makes
// (clouds/brick_map.slang) and rendered two ways into accumulations of their own,
// which `resolve_main` shows. The reference path-traces them exactly; the
// approximation marches them once, its light the sun's single scattering, `Octaves`'
// or the sphere light's (clouds/sphere_light.slang). The droplets are grey, so paths
// carry one throughput.

import atmosphere.media;
import atmosphere.phase;
import clouds.air;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.sphere_graph;
import clouds.sphere_light;
import clouds.sphere_pool;
import common.constants;
import common.rng;
import common.sampling;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;

[format("rgba32f")]
RWTexture2D<float4> bench_reference;
// rgb: radiance; a: the cloud's opacity along the view.
[format("rgba32f")]
RWTexture2D<float4> bench_approximation;
// modes/cloud_bench_sky.slang's: at x 0 the sun's irradiance, from x 1 on the
// harmonics of the sky's radiance; and the sky by direction, for the light.
Texture2D<float4> bench_sun;
Texture2D<float4> bench_sky;
// src/render/BlueNoise.zig's tile.
Texture2D<float4> blue_noise;

// Of the approximation's march, in voxels: half a voxel, as the trilinear filter
// varies within one.
static const float MARCH_STEP_VOXELS = 0.5;

// Where along its length each of the approximation's steps is read, in [0, 1), in y
// where along theirs the steps of its first step's walk towards the sun are, and in z
// where along theirs the air's are: with CLOUD_BENCH_BLUE_NOISE channels of the blue
// noise tile at the pixel, each shifted
// per accumulated sample by a step of the R4 sequence (Roberts 2018), so that the
// phases of a sample stay blue across the screen while a pixel's samples stratify; the
// shift wraps in 32-bit fixed point, which no sample count degrades. Without it, the
// hash.
float3 step_phases(uint2 pixel, uint sample, Rng rng)
{
    if ((bench.options.z & CLOUD_BENCH_BLUE_NOISE) == 0)
    {
        Rng hash = rng;
        return hash.next4().xyz;
    }
    uint2 size;
    blue_noise.GetDimensions(size.x, size.y);
    uint3 fixed = uint3(blue_noise.Load(int3(pixel % size, 0)).xyz * 4294967295.0) + sample * PHASE_SAMPLE_SHIFT;
    return float3(fixed >> 8u) * (1.0 / 16777216.0);
}
// 2^32 times the R4 sequence's first step.
static const uint PHASE_SAMPLE_SHIFT = 3518318545u;
// The R1 sequence's step, the golden ratio's fraction: by it the sun walks' phase
// moves from one of a march's steps to the next, so that they stratify along the view.
static const float PHASE_STEP = 0.6180339887498949;

// The light: the sun's irradiance and the sky's radiance, each unless it is off, and
// the direction towards the sun.
struct Light
{
    float3 sun;
    bool sky;
    float3 sun_direction;

    __init()
    {
        sun = (bench.options.z & CLOUD_BENCH_SUN) != 0 ? bench_sun.Load(int3(0, 0, 0)).rgb : float3(0.0);
        sky = (bench.options.z & CLOUD_BENCH_SKY) != 0;
        sun_direction = frame.sun_direction.xyz;
    }

    float3 sky_radiance(float3 dir)
    {
        return sky ? bench_sky.SampleLevel(linear_repeat_u, sky_uv(dir), 0.0).rgb : float3(0.0);
    }

    // What the camera sees along `dir` of the clouds' light `cloud`, which they gather
    // as though at `depth` along the view (bench units), or nowhere where it is
    // negative, and of the air: with CLOUD_BENCH_AERIAL_PERSPECTIVE the air in front
    // lights and dims the clouds, and the air behind is the sky, `passed` of whose
    // light the clouds let through; without it the whole air behind them. With the
    // sky off there is no air.
    float3 through_air(float3 dir, float3 cloud, float3 passed, float depth, float jitter)
    {
        if (!sky)
            return cloud;
        float3 origin = frame.camera_position.xyz;
        float2 span = air_span(origin, dir);
        AirMarch air = AirMarch(origin, dir, jitter, (bench.options.z & CLOUD_BENCH_AIR_SHADOWS) != 0);
        bool aerial = (bench.options.z & CLOUD_BENCH_AERIAL_PERSPECTIVE) != 0 && depth >= 0.0;
        float split = aerial ? clamp(depth * bench.origin.w, span.x, span.y) : span.x;
        AirMarch front;
        air.march(span.x, span.y, split, front);
        // The air behind the clouds is what the whole march gathers past `front`, as the
        // camera sees it: already dimmed by the air in front.
        return front.light() + front.transmittance * cloud + passed * (air.light() - front.light());
    }
};

// The camera ray of the pixel, in the bench frame: through a point drawn within the
// pixel, which antialiases the reference, or through the pixel's centre, which spares
// the approximation the wisps' sub-pixel noise.
struct CameraRay
{
    PixelSample s;
    float3 pos;
    float3 dir;

    __init(uint2 thread, uint sample_index, bool pixel_jitter)
    {
        s = PixelSample(thread);
        // Each accumulation keys its own samples, as either restarts alone.
        s.rng = Rng(thread, sample_index + frame.frame.w);
        dir = camera_direction(float2(thread) + (pixel_jitter ? s.rng.next4().xy : float2(0.5)));
        pos = to_bench(frame.camera_position.xyz);
    }
};

// What the clouds extinguish per bench unit at full density.
float bench_extinction()
{
    return bench.medium.x * bench.origin.w;
}

[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void reference_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, bench.samples.x, true);
    if (!ray.s.valid)
        return;
    Light light = Light();
    float3 sun = light.sun_direction;
    float extinction = bench_extinction();
    float3 pos = ray.pos;
    float3 dir = ray.dir;
    // The cascade the path's last collision lay in, which the next walk starts by.
    uint cascade = 0;
    float3 radiance = 0.0;
    // Where along the view the path's first collision lies, or nowhere.
    float first = -1.0;
    for (uint bounce = 0; bounce < bench.options.y; bounce++)
    {
        float t = brick_collision(pos, dir, cascade, extinction, ray.s.rng);
        if (t < 0.0)
        {
            radiance += bounce == 0 ? float3(0.0) : light.sky_radiance(dir);
            break;
        }
        if (bounce == 0)
            first = t;
        pos += t * dir;
        cascade = cascade_of(pos, cascade);
        bool reduce_peak = bounce > 0;
        if (any(light.sun > 0.0))
            radiance += light.sun * cloud_phase(dot(dir, sun), reduce_peak) * brick_transmittance(pos, sun, cascade, extinction, ray.s.rng);
        dir = sample_cloud_phase(ray.s.rng.next4().xyz, dir, reduce_peak);
    }
    radiance = light.through_air(ray.dir, radiance, float3(first < 0.0 ? 1.0 : 0.0), first, ray.s.rng.next4().x);
    float3 sum = bench.samples.x == 0 ? float3(0.0) : bench_reference[ray.s.pixel].rgb;
    bench_reference[ray.s.pixel] = float4(sum + (all(isfinite(radiance)) ? radiance : float3(0.0)), 1.0);
}

// Wrenninge, Kulla and Lundqvist 2013's octaves ("Oz: The Great and Volumetric") for
// a view: each light scattered OCTAVE_COUNT times over, octave i with its optical depth
// to the point times a^i, a share b^i, and a Henyey-Greenstein lobe of eccentricity
// c^i g, g the phase's mean cosine, so that light scattered many times arrives from
// about its source, spread wider and attenuated less the more it has scattered. Octave
// 0 is single scattering, by the phase itself. The sky's light is taken to reach a
// point along one ray, outwards from the centre of its cloud.
struct Octaves
{
    uint count;
    float scales[OCTAVE_COUNT];
    // Per unit of the sun's irradiance: each octave's share times its lobe at the angle
    // between the sun's light and the view's.
    float sun[OCTAVE_COUNT];
    // Each octave's share times the sky's radiance through its lobe about the view: the
    // sky's harmonics to order 3, each band times the lobe's Legendre moment.
    float3 sky[OCTAVE_COUNT];
    // Past these depths every octave's term is below exp(-bench.medium.w) of what an
    // isotropic scatter of unattenuated light gives, the deepest of them deciding.
    float sun_depth_max;
    float sky_depth_max;

    __init(float3 dir, Light light, float single_phase, bool on)
    {
        count = on ? OCTAVE_COUNT : 0;
        float cos_theta = dot(dir, light.sun_direction);
        float basis[SH3_COUNT] = sh_basis<3>(dir);
        float3 harmonics[SH3_COUNT];
        for (uint j = 0; j < SH3_COUNT; j++)
            harmonics[j] = light.sky ? bench_sun.Load(int3(1 + j, 0, 0)).rgb : float3(0.0);
        float scale = 1.0;
        float share = 1.0;
        float eccentricity = cloud_phase_mean_cosine(false);
        sun_depth_max = 0.0;
        sky_depth_max = 0.0;
        for (uint i = 0; i < OCTAVE_COUNT; i++)
        {
            scales[i] = scale;
            sun[i] = i == 0 ? single_phase : share * hg_phase(cos_theta, eccentricity);
            float3 radiance = 0.0;
            for (uint j = 0; j < SH3_COUNT; j++)
            {
                // Index l (l + 1) + m lies in band l = floor(sqrt(index)).
                uint band = uint(sqrt(float(j)));
                float moment = band == 0 ? 1.0 : i == 0 ? cloud_phase_moment(band, false) : pow(eccentricity, float(band));
                radiance += moment * basis[j] * harmonics[j];
            }
            sky[i] = share * max(radiance, 0.0);
            if (i < count)
            {
                sun_depth_max = max(sun_depth_max, (bench.medium.w + log(max(4.0 * PI * sun[i], 1.0))) / scale);
                sky_depth_max = max(sky_depth_max, max(bench.medium.w + log(share), 0.0) / scale);
            }
            scale *= OCTAVE_ATTENUATION;
            share *= OCTAVE_CONTRIBUTION;
            eccentricity *= OCTAVE_ECCENTRICITY;
        }
    }

    // The sun's light the octaves scatter along the view where its optical depth is
    // `depth`, per unit irradiance and scattering coefficient.
    float sun_light(float depth)
    {
        float light = 0.0;
        for (uint i = 0; i < count; i++)
            light += sun[i] * exp(-scales[i] * depth);
        return light;
    }

    // The sky's, where the optical depth to the sky is `depth`.
    float3 sky_light(float depth)
    {
        float3 light = 0.0;
        for (uint i = 0; i < count; i++)
            light += sky[i] * exp(-scales[i] * depth);
        return light;
    }
};

// The paper's: 8 octaves, and a, b and c each one half.
static const uint OCTAVE_COUNT = 8;
static const float OCTAVE_ATTENUATION = 0.5;
static const float OCTAVE_CONTRIBUTION = 0.5;
static const float OCTAVE_ECCENTRICITY = 0.5;

// A march along the view: what it has gathered so far, and what each step adds.
interface IViewMarch
{
    // The cascade the march is in, which its light's walks start by.
    [mutating]
    void enter(uint cascade);
    bool active();
    // The optical depth it has attenuated by so far, with which its steps lengthen.
    float depth();
    // A step of length `dt` at `position`, of extinction `extinction` > 0, in the
    // stretch `walk` is at.
    [mutating]
    void step(BrickWalk walk, float3 position, float extinction, float dt, inout Rng rng);
};

// The approximation's march. The octaves take the sky's light to reach a point along
// one line, out of the middle of its cloud's box and no farther than the box: in a sky
// of clouds a line that goes on meets others, which a cloud's own shade is not.
struct ViewMarch : IViewMarch
{
    uint cascade;
    float3 camera;
    Light light;
    bool sun_shines;
    float single_phase;
    // With a count, the sun's and the sky's light at every order, in place of the
    // sun's single scattering.
    Octaves octaves;
    float3 radiance;
    float transmittance;

    __init(float3 camera, float3 dir, bool octaves_on)
    {
        cascade = 0;
        this.camera = camera;
        light = Light();
        sun_shines = any(light.sun > 0.0);
        single_phase = cloud_phase(dot(dir, light.sun_direction), false);
        octaves = Octaves(dir, light, single_phase, octaves_on);
        radiance = 0.0;
        transmittance = 1.0;
    }

    [mutating]
    void enter(uint cascade)
    {
        this.cascade = cascade;
    }

    bool active()
    {
        return transmittance > bench.medium.z;
    }

    float depth()
    {
        return -log(transmittance);
    }

    [mutating]
    void step(BrickWalk walk, float3 position, float extinction, float dt, inout Rng rng)
    {
        float step_depth = extinction * dt;
        float weight = extinction * transmittance * step_integral(step_depth) * dt;
        float full = bench_extinction();
        if (octaves.count > 0)
        {
            float2 offsets = rng.next4().xy;
            if (sun_shines)
                radiance += weight * light.sun * octaves.sun_light(brick_optical_depth(position, light.sun_direction, cascade, full, FLOAT_MAX, octaves.sun_depth_max, offsets.x));
            if (light.sky)
            {
                float4 out_of = cloud_outwards(position, camera);
                radiance += weight * octaves.sky_light(brick_optical_depth(position, out_of.xyz, cascade, full, out_of.w, octaves.sky_depth_max, offsets.y));
            }
        }
        else if (sun_shines)
        {
            // The march towards the sun stops where what it drops, the phase over the
            // isotropic one times exp(-depth), is below exp(-bench.medium.w): the
            // forward peak would show a cut at a fixed depth.
            float depth_max = bench.medium.w + log(max(4.0 * PI * single_phase, 1.0));
            radiance += weight * light.sun * single_phase * exp(-brick_optical_depth(position, light.sun_direction, cascade, full, FLOAT_MAX, depth_max, rng.next4().x));
        }
        transmittance *= exp(-step_depth);
    }
};

// Steps `march` along the ray through the bricks, each step read `phase` of its length
// along. A step is half a voxel of the cascade it is in, as the filter varies within
// one, unless the density it reads makes that more optical depth than `march_steps`
// allows a step: it is then cut to what is allowed, though no shorter than half a
// voxel of the first cascade, and read again. A far cascade's voxel is many mean
// free paths, and a step that long would read its light too deep in the cloud. With
// CLOUD_BENCH_DEEP_STEPS the half voxel lengthens with the depth marched as the
// allowed depth does: what a longer step misses of the filter counts the less there
// too. Returns where along the view the cloud lies, its steps' distances weighted by
// how much of the view each covers, or -1 where there is none.
float march_bricks<M : IViewMarch>(inout M march, float3 pos, float3 dir, float phase, inout Rng rng)
{
    // What the cloud covers so far, and its distances so weighted.
    float2 covered = 0.0;
    float extinction = bench_extinction();
    float shortest = MARCH_STEP_VOXELS * brick_edge(0) / float(BRICK_VOXELS) / bench.march.x;
    bool deep_steps = (bench.options.z & CLOUD_BENCH_DEEP_STEPS) != 0;
    for (BrickWalk walk = BrickWalk(pos, dir, 0.0, 0); walk.active() && march.active(); walk.advance())
    {
        if (walk.air())
            continue;
        march.enter(walk.cascade);
        float longest = MARCH_STEP_VOXELS * walk.voxel() / bench.march.x;
        float t = walk.start;
        while (t < walk.stop && march.active())
        {
            float dt = min(deep_steps ? longest * (1.0 + march.depth()) : longest, walk.stop - t);
            float3 position = pos + (t + phase * dt) * dir;
            float density = walk.density(position);
            float allowed = max(STEP_MAJORANT_DEPTH * (1.0 + march.depth()) / (bench.march.x * extinction * density), shortest);
            if (dt > allowed)
            {
                dt = allowed;
                position = pos + (t + phase * dt) * dir;
                density = walk.density(position);
            }
            if (density > 0.0)
            {
                march.step(walk, position, extinction * density, dt, rng);
                float cover = (1.0 - covered.x) * (1.0 - exp(-extinction * density * dt));
                covered += cover * float2(1.0, t + phase * dt);
            }
            t += dt;
        }
    }
    return covered.x > 0.0 ? covered.y / covered.x : -1.0;
}

// The approximation: the sun's single scattering, or with more bounces the octaves'
// light.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void approximation_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, bench.samples.y, false);
    if (!ray.s.valid)
        return;
    float3 phases = step_phases(ray.s.pixel, bench.samples.y + frame.frame.w, ray.s.rng);
    ViewMarch march = ViewMarch(ray.pos, ray.dir, bench.options.y > 1);
    float depth = march_bricks(march, ray.pos, ray.dir, phases.x, ray.s.rng);
    float3 radiance = march.light.through_air(ray.dir, march.radiance, float3(march.transmittance), depth, phases.z);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - march.transmittance);
}

// The sphere light's march along the view (clouds/sphere_graph.slang). The sun's beam
// through the rescaled medium, whose extinction is `share` of the cloud's, scatters
// isotropically there and fades through it on its way to the view; the solve's
// fluence scatters and fades as that beam does; the forward series fades through the
// whole extinction. The depth towards the sun is walked from each step, or with
// CLOUD_BENCH_SUN_RAYS read from the bricks' sun depths. The fluence is the bricks', or with
// CLOUD_BENCH_SPHERE_LIGHT_DIRECT read from the spheres at the step itself.
struct LightMarch : IViewMarch
{
    uint cascade;
    Light light;
    bool sun_shines;
    bool direct;
    bool sun_rays;
    // Of the cosine between the sun's light and the view's: `forward_single` and
    // `forward_angle`.
    float single_phase;
    float series_angle;
    float share;
    // The rescaled medium's extinction at unit density.
    float transport;
    float3 radiance;
    // Through the rescaled medium.
    float transmittance;
    // The optical depth along the view so far.
    float view_depth;
    // Where along their length the steps of the next step's walk towards the sun are
    // read.
    float sun_phase;

    __init(float3 dir, float sun_phase)
    {
        this.sun_phase = sun_phase;
        cascade = 0;
        light = Light();
        sun_shines = any(light.sun > 0.0);
        direct = (bench.options.z & CLOUD_BENCH_SPHERE_LIGHT_DIRECT) != 0;
        sun_rays = (bench.options.z & CLOUD_BENCH_SUN_RAYS) != 0;
        float cos_theta = dot(dir, light.sun_direction);
        single_phase = forward_single(cos_theta);
        series_angle = forward_angle(cos_theta);
        share = 1.0 - cloud_phase_mean_cosine(true);
        transport = graph_transport();
        radiance = 0.0;
        transmittance = 1.0;
        view_depth = 0.0;
    }

    [mutating]
    void enter(uint cascade)
    {
        this.cascade = cascade;
    }

    bool active()
    {
        return transmittance > bench.medium.z;
    }

    float depth()
    {
        return -log(transmittance);
    }

    [mutating]
    void step(BrickWalk walk, float3 position, float extinction, float dt, inout Rng rng)
    {
        float step_depth = share * extinction * dt;
        float rescaled = share * extinction * transmittance * step_integral(step_depth) * dt / (4.0 * PI);
        float2 offsets = float2(sun_phase, rng.next4().y);
        sun_phase = frac(sun_phase + PHASE_STEP);
        float full = bench_extinction();
        // The optical depth towards the sun, as far as the series tells depths apart.
        float towards = 0.0;
        if (sun_shines)
            towards = sun_rays ? walk.sun_depth(position, full, SERIES_DEPTH_MAX, offsets.x) : brick_optical_depth(position, light.sun_direction, cascade, full, FLOAT_MAX, SERIES_DEPTH_MAX, offsets.x);
        float4 fluence = walk.light(position);
        if (direct)
        {
            float4 gradient[3];
            float whole;
            fluence = graph_fluence(position, cascade, transport, gradient, whole);
            float past = sun_shines ? brick_optical_depth(position, -light.sun_direction, cascade, full, FLOAT_MAX, SERIES_DEPTH_MAX, offsets.y) : 0.0;
            fluence = corrected_fluence(fluence, gradient, light.sun_direction, float2(towards, past), transport, (bench.options.z & CLOUD_BENCH_CUT_SKIPS_TABLE) != 0 ? whole : 1.0);
        }
        if (sun_shines)
        {
            float forward = forward_series(towards + view_depth + 0.5 * extinction * dt, single_phase, series_angle);
            // The network's fluence is the whole less this beam at the bricks' nodes,
            // which between them may come out below none.
            radiance += light.sun * (rescaled * max(exp(-share * towards) + fluence.x, 0.0) + extinction * dt * forward);
        }
        radiance += rescaled * fluence.yzw;
        transmittance *= exp(-step_depth);
        view_depth += extinction * dt;
    }
};

// The approximation by the sphere light. The rescaled medium counts the light the
// cloud scatters into its forward peak as passing straight on, so what it lets through
// is the sky behind the pixel; the coverage is the whole extinction's.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void sphere_light_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, bench.samples.y, false);
    if (!ray.s.valid)
        return;
    float3 phases = step_phases(ray.s.pixel, bench.samples.y + frame.frame.w, ray.s.rng);
    LightMarch march = LightMarch(ray.dir, phases.y);
    float depth = march_bricks(march, ray.pos, ray.dir, phases.x, ray.s.rng);
    float3 radiance = march.light.through_air(ray.dir, march.radiance, float3(march.transmittance), depth, phases.z);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - exp(-march.view_depth));
}

// The optical depth along the view past which the preview shows the cloud opaque.
static const float PREVIEW_DEPTH_MAX = 6.0;

// The clouds' density alone along the pixel's centre, white over the sky by its
// opacity: a flat stand-in for placing them, a march per pixel and nothing more. The
// white is what a surface facing the sun and the zenith would reflect.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void preview_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, 0, false);
    if (!ray.s.valid)
        return;
    Light light = Light();
    float depth = brick_optical_depth(ray.pos, ray.dir, 0, bench_extinction(), FLOAT_MAX, PREVIEW_DEPTH_MAX, 0.5);
    float3 white = light.sun / PI + light.sky_radiance(float3(0.0, 1.0, 0.0));
    float3 shown = lerp(light.through_air(ray.dir, 0.0, 1.0, -1.0, 0.5), white, 1.0 - exp(-depth));
    accum[ray.s.pixel] = float4(shown * float(frame.frame.x + 1), 1.0);
}

static const float3 REC709_LUMINANCE = float3(0.2126, 0.7152, 0.0722);
// Tints of the error view at a factor of two too bright and too dark.
static const float3 BRIGHTER_TINT = float3(1.0, 0.15, 0.1);
static const float3 DARKER_TINT = float3(0.1, 0.35, 1.0);

// Writes the view's mean into `accum`, scaled so that the display pass's division by
// the frame count leaves it as it is.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void resolve_main(uint3 thread: SV_DispatchThreadID)
{
    PixelSample s = PixelSample(thread.xy);
    if (!s.valid)
        return;
    float3 reference = bench.samples.x > 0 ? bench_reference[s.pixel].rgb / float(bench.samples.x) : float3(0.0);
    float4 approximation = bench.samples.y > 0 ? bench_approximation[s.pixel] / float(bench.samples.y) : float4(0.0);
    float3 shown;
    switch (bench.options.x)
    {
    case CLOUD_BENCH_VIEW_REFERENCE:
        shown = reference;
        break;
    case CLOUD_BENCH_VIEW_APPROXIMATION:
        shown = approximation.rgb;
        break;
    case CLOUD_BENCH_VIEW_SPLIT:
    {
        uint middle = frame.frame.y / 2;
        shown = s.pixel.x < middle ? reference : s.pixel.x > middle ? approximation.rgb : float3(0.0);
        break;
    }
    case CLOUD_BENCH_VIEW_ERROR:
    {
        float luminance = dot(reference, REC709_LUMINANCE);
        float error = clamp(log2(dot(approximation.rgb, REC709_LUMINANCE) / luminance), -1.0, 1.0);
        float3 tint = lerp(float3(1.0), error > 0.0 ? BRIGHTER_TINT : DARKER_TINT, abs(error));
        shown = luminance > 0.0 ? luminance * tint : float3(0.0);
        break;
    }
    default:
        shown = approximation.a;
        break;
    }
    accum[s.pixel] = float4(shown * float(frame.frame.x + 1), 1.0);
}
