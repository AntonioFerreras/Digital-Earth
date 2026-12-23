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
import clouds.cloud_record;
import clouds.sky_probes;
import clouds.sphere_graph;
import clouds.sphere_light;
import clouds.sphere_lists;
import clouds.sphere_pool;
import clouds.view_network;
import common.constants;
import common.rng;
import common.sampling;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;
import spectral.cie;

[format("rgba32f")]
RWTexture2D<float4> bench_reference;
// rgb: radiance; a: the cloud's opacity along the view.
[format("rgba32f")]
RWTexture2D<float4> bench_approximation;
// At the approximation's size: this frame's hit distance along the view, bench units, or
// -1 where the view hits no cloud; and the previous frame's approximation, which the
// reprojection view carries forward.
[format("r32f")]
RWTexture2D<float> bench_depth;
[format("rgba32f")]
RWTexture2D<float4> bench_previous;
// What DLSS reads, row 0 at the top (src/gpu/DlssFeature.zig): the colour, depth and
// motion at the approximation's size and the exposure; and what it writes, at the
// image's size.
[format("rgba16f")]
RWTexture2D<float4> bench_dlss_color;
[format("r32f")]
RWTexture2D<float> bench_dlss_depth;
[format("rg16f")]
RWTexture2D<float2> bench_dlss_motion;
[format("r32f")]
RWTexture2D<float> bench_dlss_exposure;
[format("rgba16f")]
RWTexture2D<float4> bench_upscaled;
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
// noise tile at the pixel, each shifted per `sample`, an accumulated sample or a
// frame, by a step of the R4 sequence (Roberts 2018), so that the phases of a sample
// stay blue across the screen while a pixel's samples stratify; the shift wraps in
// 32-bit fixed point, which no sample count degrades. Without it, the hash.
float4 step_phases(uint2 pixel, uint sample, Rng rng)
{
    if ((bench.options.z & CLOUD_BENCH_BLUE_NOISE) == 0)
    {
        Rng hash = rng;
        return hash.next4();
    }
    uint2 size;
    blue_noise.GetDimensions(size.x, size.y);
    uint4 fixed = uint4(blue_noise.Load(int3(pixel % size, 0)) * 4294967295.0) + sample * PHASE_SAMPLE_SHIFT;
    return float4(fixed >> 8u) * (1.0 / 16777216.0);
}
// 2^32 times the R4 sequence's four steps (Roberts 2018).
static const uint4 PHASE_SAMPLE_SHIFT = uint4(3518318545u, 2882109692u, 2360944615u, 1934021303u);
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
        bool ground = air_hits_ground(origin, dir);
        air.march(span.x, span.y, split, front, ground);
        // At horizon range a ray can leave the planet again and meet
        // the far cloud layer. The intervening surface occludes it.
        if ((bench.options.z & CLOUD_BENCH_DISTANT_MOUNDS) != 0 && ground && depth * bench.origin.w > span.y)
            return air.light();
        // The air behind the clouds is what the whole march gathers past `front`, as the
        // camera sees it: already dimmed by the air in front.
        return front.light() + front.transmittance * cloud + passed * (air.light() - front.light());
    }
};

// The camera ray of the pixel of an image of `size` pixels, in the bench frame: through
// a point drawn within the pixel, which antialiases the reference, or through the
// pixel's centre shifted by `offset`, which spares the approximation the wisps'
// sub-pixel noise within a frame.
struct CameraRay
{
    PixelSample s;
    float3 pos;
    float3 dir;

    __init(uint2 thread, uint2 size, uint sample_index, bool pixel_jitter, float2 offset)
    {
        s = PixelSample(thread);
        s.valid = all(thread < size);
        // Each accumulation keys its own samples, as either restarts alone.
        s.rng = Rng(thread, sample_index + frame.frame.w);
        dir = camera_direction(float2(thread) + (pixel_jitter ? s.rng.next4().xy : 0.5 + offset), float2(size));
        pos = camera_bench();
    }
};

// The approximation's ray of the thread's pixel at its render size, keyed and shifted
// as the bench says for this frame.
CameraRay approximation_ray(uint2 thread)
{
    return CameraRay(thread, bench.render.xy, bench.render.z, false, bench.jitter.xy);
}

// What the clouds extinguish per bench unit at full density.
float bench_extinction()
{
    return bench.medium.x * bench.origin.w;
}

[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void reference_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, frame.frame.yz, bench.samples.x, true, float2(0.0));
    if (!ray.s.valid)
        return;
    Light light = Light();
    bool sun_on = (bench.options.z & CLOUD_BENCH_SUN) != 0;
    Air ref_air = Air();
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
            if (bounce > 0 && light.sky)
            {
                if ((bench.options.z & CLOUD_BENCH_SPATIAL_SKY) != 0)
                {
                    float3 world = bench.origin.xyz + pos * bench.origin.w;
                    float r = length(world);
                    if (r < PLANET_RADIUS + 1.0)
                        world *= (PLANET_RADIUS + 1.0) / max(r, 1.0);
                    float2 span = air_span(world, dir);
                    AirMarch air = AirMarch(world, dir, ray.s.rng.next4().x, true);
                    AirMarch unused;
                    air.march(span.x, span.y, span.y, unused, air_hits_ground(world, dir));
                    radiance += air.light();
                }
                else
                    radiance += light.sky_radiance(dir);
            }
            break;
        }
        if (bounce == 0)
            first = t;
        pos += t * dir;
        cascade = cascade_of(pos, cascade);
        bool reduce_peak = bounce > 0;
        if (sun_on)
        {
            float3 local_sun = ref_air.sun_irradiance(bench.origin.xyz + pos * bench.origin.w, sun);
            if (any(local_sun > 0.0))
                radiance += local_sun * cloud_phase(dot(dir, sun), reduce_peak) * brick_transmittance(pos, sun, cascade, extinction, ray.s.rng);
        }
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
        return -log(max(transmittance, FLOAT_MIN));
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
            float depth_now = march.depth();
            float dt = min(deep_steps ? longest * (1.0 + depth_now) : longest, walk.stop - t);
            float3 position = pos + (t + phase * dt) * dir;
            float density = walk.density(position);
            for (uint refine = 0; refine < 4; refine++)
            {
                float allowed = density > 0.0 ? max(STEP_MAJORANT_DEPTH * (1.0 + depth_now) / (bench.march.x * extinction * density), shortest) : dt;
                if (dt <= allowed)
                    break;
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
    CameraRay ray = approximation_ray(thread.xy);
    if (!ray.s.valid)
        return;
    float4 phases = step_phases(ray.s.pixel, bench.render.z + frame.frame.w, ray.s.rng);
    ViewMarch march = ViewMarch(ray.pos, ray.dir, bench.options.y > 1);
    float depth = march_bricks(march, ray.pos, ray.dir, phases.x, ray.s.rng);
    float3 radiance = march.light.through_air(ray.dir, march.radiance, float3(march.transmittance), depth, phases.z);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - march.transmittance);
    bench_depth[ray.s.pixel] = depth;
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
        return -log(max(transmittance, FLOAT_MIN));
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
            towards = walk.sun_depth(position, full, SERIES_DEPTH_MAX, offsets.x);
        float4 fluence = walk.light(position);
        if (direct)
        {
            float4 gradient[3];
            float whole;
            fluence = graph_fluence(position, cascade, transport, gradient, whole);
            float past = sun_shines ? brick_optical_depth(position, -light.sun_direction, cascade, full, FLOAT_MAX, SERIES_DEPTH_MAX, offsets.y) : 0.0;
            fluence = corrected_fluence(fluence, gradient, light.sun_direction, float2(towards, past), transport, (bench.options.z & CLOUD_BENCH_CUT_SKIPS_TABLE) != 0 ? whole : 1.0);
        }
        if (sun_shines && !direct && bench.far_light.w != 0)
            fluence.x = walk.carried_sun(position, share * towards, share * SERIES_DEPTH_MAX);
        if (sun_shines)
        {
            float forward = forward_series(towards + view_depth + 0.5 * extinction * dt, single_phase, series_angle);
            // The nodes hold the whole less this beam there, which the paths' noise may
            // leave below none.
            radiance += light.sun * (rescaled * max(exp(-share * towards) + fluence.x, 0.0) + extinction * dt * forward);
        }
        radiance += rescaled * fluence.yzw;
        transmittance *= exp(-step_depth);
        view_depth += extinction * dt;
    }
};

// The approximation lit by the view network. The sun's single scatter is marched at
// every step, the depth towards the sun walked or, with CLOUD_BENCH_SUN_RAYS, read from
// the bricks' sun depths; the rest of the light is the network's at the points where the
// view's opacity crosses each of `bench.detail.w` even shares of it, `drawn` of the way
// into each, each point standing for its share.
struct NetworkMarch : IViewMarch
{
    uint cascade;
    bool sun_on;
    Air air;
    float3 sun_dir;
    float3 sun_pos;
    float3 local_sun;
    float single_phase;
    float sun_phase;
    float3 radiance;
    float transmittance;
    // Cumulative optical depth along the view: additive so `depth()` and `onward()` stay
    // finite even when `transmittance` underflows to 0 on deep high-cascade steps.
    float view_depth;
    uint shares;
    float drawn;
    uint found;
    // xyz the point, w its cascade.
    float4 points[VIEW_NETWORK_POINTS_MAX];
    // How far into its step a point lies, and the cumulative optical depth at each point.
    float along;
    float4 through_depth;
    // Weighted reservoir over the partial tail opacity bucket `[n_full / shares, seen_opacity]`
    // so semi-transparent clouds (fractus, cloud edges) never drop to 0 or jump by 1/shares.
    float seen_opacity;
    uint tail_bucket;
    float tail_weight;
    float4 tail_point;
    float tail_depth;
    // The transmittance the march goes down to: the view's depth limit behind its last point,
    // so that the cloud behind every point is measured as deep as the view sees into cloud.
    float stop;

    __init(float3 dir, float sun_phase, float drawn, float along)
    {
        cascade = 0;
        sun_on = (bench.options.z & CLOUD_BENCH_SUN) != 0;
        air = Air();
        sun_dir = frame.sun_direction.xyz;
        sun_pos = float3(1e30);
        local_sun = 0.0;
        single_phase = cloud_phase(dot(dir, sun_dir), false);
        this.sun_phase = sun_phase;
        radiance = 0.0;
        transmittance = 1.0;
        view_depth = 0.0;
        shares = clamp(bench.detail.w, 1, VIEW_NETWORK_POINTS_MAX);
        this.drawn = drawn;
        found = 0;
        points = {};
        this.along = along;
        through_depth = 0.0;
        seen_opacity = 0.0;
        tail_bucket = 0;
        tail_weight = 0.0;
        tail_point = 0.0;
        tail_depth = 0.0;
        stop = bench.medium.z;
    }

    [mutating]
    void enter(uint cascade)
    {
        this.cascade = cascade;
    }

    bool active()
    {
        return transmittance > stop;
    }

    float depth()
    {
        return view_depth;
    }

    // The optical depth of the cloud behind point `point`, followed past the view's limit
    // as the samples' walk follows it.
    float onward(uint point)
    {
        return max(view_depth - through_depth[point], 0.0);
    }

    // Appends the tail reservoir point when the last partial bucket was not crossed by
    // the blue-noise threshold, returning the number of full `1 / shares` buckets and
    // the exact weight `tail_w` of the final partial point.
    [mutating]
    uint finalize(out float tail_w)
    {
        uint n_full = min(uint(floor(seen_opacity * float(shares))), shares);
        tail_w = max(seen_opacity - float(n_full) / float(shares), 0.0);
        if (n_full < shares && tail_w > 0.0 && found == n_full && tail_weight > 0.0)
        {
            points[found] = tail_point;
            through_depth[found] = tail_depth;
            found++;
        }
        if (found < n_full)
            n_full = found;
        return n_full;
    }

    [mutating]
    void step(BrickWalk walk, float3 position, float extinction, float dt, inout Rng rng)
    {
        float step_depth = extinction * dt;
        // Past the view's depth limit a step lights nothing and lists no point.
        bool seen = transmittance > bench.medium.z;
        if (seen && sun_on)
        {
            float3 delta = position - sun_pos;
            if (dot(delta, delta) > 400.0)
            {
                sun_pos = position;
                local_sun = air.sun_irradiance(bench.origin.xyz + position * bench.origin.w, sun_dir);
            }
            if (any(local_sun > 0.0))
            {
                float full = bench_extinction();
                // The march towards the sun stops where what it drops, the phase over the
                // isotropic one times exp(-depth), is below exp(-bench.medium.w).
                float depth_max = bench.medium.w + log(max(4.0 * PI * single_phase, 1.0));
                float towards = walk.sun_depth(position, full, depth_max, sun_phase);
                sun_phase = frac(sun_phase + PHASE_STEP);
                radiance += extinction * transmittance * step_integral(step_depth) * dt * local_sun * single_phase * exp(-towards);
            }
        }
        float o_prev = 1.0 - transmittance;
        float point_depth = view_depth + along * step_depth;
        float at_point = transmittance * exp(-along * step_depth);
        view_depth += step_depth;
        transmittance *= exp(-step_depth);
        float opacity = 1.0 - transmittance;
        if (seen)
        {
            seen_opacity = opacity;
            while (found < shares && (float(found) + drawn) / float(shares) < opacity)
            {
                points[found] = float4(position, float(walk.cascade));
                through_depth[found] = point_depth;
                stop = bench.medium.z * at_point;
                found++;
            }
            uint b = min(uint(floor(opacity * float(shares))), shares - 1);
            if (b != tail_bucket)
            {
                tail_bucket = b;
                tail_weight = 0.0;
            }
            float bucket_lo = float(tail_bucket) / float(shares);
            float w_in = opacity - max(o_prev, bucket_lo);
            if (w_in > 0.0)
            {
                tail_weight += w_in;
                if (rng.next4().x * tail_weight < w_in)
                {
                    tail_point = float4(position, float(walk.cascade));
                    tail_depth = point_depth;
                    if (found <= tail_bucket)
                        stop = bench.medium.z * at_point;
                }
            }
        }
    }
};
// scene.zig's `view_network_points_max`.
static const uint VIEW_NETWORK_POINTS_MAX = 4;

// The view network's points as the march lists them, each its position and its pixel
// and cascade; once `view_network_points` has lit it, the light it scatters towards
// the camera, before its share.
RWStructuredBuffer<uint4> bench_points;
// Cascade-binned point indices preserving intra-wave screen-space ray ordering.
RWStructuredBuffer<uint> bench_point_order;
// Per pixel, three entries: the march's single-scattered radiance and the view's
// transmittance; then where along it the cloud lies, and where its points begin in
// `bench_points` and how many there are; then the optical depth of the cloud behind
// each of its points.
RWStructuredBuffer<uint4> bench_pixel_points;
// The points listed so far; `view_network_points`' groups; their count; sort groups; cascade histograms.
RWStructuredBuffer<uint> bench_point_count;
StructuredBuffer<uint> brick_cursor;
static const uint CURSOR_PENDING_REMAINING = 29;
static const uint POINT_GROUP_ROW = 1u << 10;
static const uint POINT_GROUP_THREADS = VIEW_GROUP_THREADS;
static const uint SORT_GROUP_THREADS = 256;
static const uint POINT_CASCADE_BITS = 3;
static const uint SORT_X_STRIPS = 32;
static const uint SORT_BINS = BRICK_CASCADES_MAX * SORT_X_STRIPS;
static const uint SORT_HIST_OFFSET = 8;
static const uint SORT_PREFIX_OFFSET = SORT_HIST_OFFSET + SORT_BINS;

uint point_sort_bin(uint w)
{
    uint c = min(w & ((1u << POINT_CASCADE_BITS) - 1), BRICK_CASCADES_MAX - 1);
    uint width = max(bench.render.x, 1u);
    uint px = (w >> POINT_CASCADE_BITS) % width;
    uint strip = min((px * SORT_X_STRIPS) / width, SORT_X_STRIPS - 1);
    return c * SORT_X_STRIPS + strip;
}

static groupshared uint s_sort_hist[SORT_BINS];
static groupshared uint s_sort_base[SORT_BINS];

// The march of the view network's light: the sun's single scatter, and the points
// that the network lights, listed for `view_network_points` with a wave's points
// together, so that its waves run the network full. Apart, the march keeps the few
// registers it needs and the network's waves hold no pixel of sky.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformBallot, spvGroupNonUniformArithmetic)]
void view_network_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = approximation_ray(thread.xy);
    if (!ray.s.valid)
        return;
    float4 phases = step_phases(ray.s.pixel, bench.render.z + frame.frame.w, ray.s.rng);
    NetworkMarch march = NetworkMarch(ray.dir, phases.y, phases.w, phases.x);
    float depth = march_bricks(march, ray.pos, ray.dir, phases.x, ray.s.rng);
    float tail_w = 0.0;
    uint n_full = march.finalize(tail_w);
    uint wave_found = WaveActiveSum(march.found);
    uint listed = 0;
    if (WaveIsFirstLane() && wave_found > 0)
        InterlockedAdd(bench_point_count[0], wave_found, listed);
    uint first = WaveReadLaneFirst(listed) + WavePrefixSum(march.found);
    uint pixel = ray.s.pixel.y * bench.render.x + ray.s.pixel.x;
    for (uint k = 0; k < march.found; k++)
    {
        uint c = min(uint(march.points[k].w), BRICK_CASCADES_MAX - 1);
        bench_points[first + k] = uint4(asuint(march.points[k].xyz), pixel << POINT_CASCADE_BITS | c);
    }
    bench_pixel_points[3 * pixel] = uint4(asuint(march.radiance), asuint(march.transmittance));
    bench_pixel_points[3 * pixel + 1] = uint4(asuint(depth), first, march.found | (n_full << 4), asuint(tail_w));
    float4 onward = 0.0;
    for (uint k = 0; k < march.found; k++)
        onward[k] = march.onward(k);
    bench_pixel_points[3 * pixel + 2] = asuint(onward);
}

// Phase 0 (`bench.samples.z == 0`): prepares indirect dispatch groups for (cascade, X-strip)
// counting, sorting, and network evaluation, resetting `bench_point_count[0]` and the 256
// histogram bins. Phase 1 (`bench.samples.z != 0`): turns bin counts into prefix offsets.
[shader("compute")]
[numthreads(SORT_BINS, 1, 1)]
void view_network_point_groups(uint index: SV_GroupIndex)
{
    if (bench.samples.z == 0)
    {
        if (index == 0)
        {
            uint count = bench_point_count[0];
            uint groups = (count + POINT_GROUP_THREADS - 1) / POINT_GROUP_THREADS;
            bench_point_count[1] = min(groups, POINT_GROUP_ROW);
            bench_point_count[2] = (groups + POINT_GROUP_ROW - 1) / POINT_GROUP_ROW;
            bench_point_count[3] = 1;
            bench_point_count[4] = count;
            bench_point_count[0] = 0;

            uint sort_groups = (count + SORT_GROUP_THREADS - 1) / SORT_GROUP_THREADS;
            bench_point_count[5] = min(sort_groups, POINT_GROUP_ROW);
            bench_point_count[6] = (sort_groups + POINT_GROUP_ROW - 1) / POINT_GROUP_ROW;
            bench_point_count[7] = 1;
        }
        bench_point_count[SORT_HIST_OFFSET + index] = 0;
    }
    else
    {
        uint n = bench_point_count[SORT_HIST_OFFSET + index];
        bench_point_count[SORT_HIST_OFFSET + index] = 0;
        s_sort_hist[index] = n;
        GroupMemoryBarrierWithGroupSync();
        if (index == 0)
        {
            uint prefix = 0;
            for (uint b = 0; b < SORT_BINS; b++)
            {
                uint c = s_sort_hist[b];
                s_sort_base[b] = prefix;
                prefix += c;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        bench_point_count[SORT_PREFIX_OFFSET + index] = s_sort_base[index];
    }
}

// Counts points across 256 (cascade, X-strip) bins using workgroup-shared privatization.
[shader("compute")]
[numthreads(SORT_GROUP_THREADS, 1, 1)]
void view_network_count_cascades(uint3 group: SV_GroupID, uint index: SV_GroupIndex)
{
    s_sort_hist[index] = 0;
    GroupMemoryBarrierWithGroupSync();

    uint at = (group.y * POINT_GROUP_ROW + group.x) * SORT_GROUP_THREADS + index;
    if (at < bench_point_count[4])
        InterlockedAdd(s_sort_hist[point_sort_bin(bench_points[at].w)], 1u);
    GroupMemoryBarrierWithGroupSync();

    uint n = s_sort_hist[index];
    if (n > 0)
        InterlockedAdd(bench_point_count[SORT_HIST_OFFSET + index], n);
}

// Scatters point indices into `bench_point_order` grouped by (cascade, 32 vertical screen
// strips) while preserving intra-wave 2D screen-tile ray ordering via subgroup leader election.
[shader("compute")]
[numthreads(SORT_GROUP_THREADS, 1, 1)]
[require(spvGroupNonUniform, spvGroupNonUniformBallot, spvGroupNonUniformVote)]
void view_network_sort_points(uint3 group: SV_GroupID, uint index: SV_GroupIndex)
{
    uint at = (group.y * POINT_GROUP_ROW + group.x) * SORT_GROUP_THREADS + index;
    if (at >= bench_point_count[4])
        return;
    uint bin = point_sort_bin(bench_points[at].w);
    bool done = false;
    for (uint iter = 0; iter < 32; iter++)
    {
        if (!done)
        {
            uint leader_bin = WaveReadLaneFirst(bin);
            bool match = (bin == leader_bin);
            uint wave_cnt = WaveActiveCountBits(match);
            uint base = 0;
            if (WaveIsFirstLane())
                InterlockedAdd(bench_point_count[SORT_PREFIX_OFFSET + leader_bin], wave_cnt, base);
            base = WaveReadLaneFirst(base);
            if (match)
            {
                bench_point_order[base + WavePrefixCountBits(match)] = at;
                done = true;
            }
        }
        if (WaveActiveAllTrue(done))
            break;
    }
}

bool brick_point_lookup(float3 pos, uint cascade, uint2 rows, out uint word, out float3 low)
{
    float edge = view_cascade_edge(cascade);
    float inv_edge = view_cascade_inv_edge(cascade);
    float3 corner = view_cascade_corner(cascade);
    uint3 ext = bricks.extent.xyz;
    uint3 brick = min(uint3(max((pos - corner) * inv_edge, 0.0)), ext - 1);
    word = 0;
    low = corner + float3(brick) * edge;
    if (brick.y < rows.x || brick.y >= rows.y)
        return false;
    if ((brick_groups[group_index(cascade, brick / GROUP_BRICKS)] & GROUP_OCCUPIED) == 0)
        return false;
    word = brick_table[brick_index(cascade, brick)];
    return (word & BRICK_SOLID) != 0 || (word >> BRICK_SLOT_SHIFT) != 0;
}

float brick_point_density(float3 pos, uint cascade, uint word, float3 low)
{
    if ((word & BRICK_SOLID) != 0)
        return 1.0;
    uint slot = word >> BRICK_SLOT_SHIFT;
    if (slot == 0)
        return 0.0;
    float3 within = saturate((pos - low) * view_cascade_inv_edge(cascade)) * float(BRICK_VOXELS);
    float3 texel = float3(slot_texel(slot - 1)) + 0.5 + within;
    float root = brick_voxels.SampleLevel(linear_clamp, texel * bricks.texel.xyz, 0.0);
    return root * root;
}

// With CLOUD_BENCH_VIEW_AVERAGE, the point the view network takes for `pos`, a point of
// cascade `near` or a later one: one drawn evenly within a ball a mean free path
// across about it at the cloud's mean density there (the pyramid's first level), which a
// frame draws anew, so that the frames' light is the network's averaged over the length
// past which light that has scattered again is smooth. `pos` itself where the drawn point
// is air.
float3 averaged_point(float3 pos, uint near, inout uint cascade, inout uint word, inout float3 low, out float sampled_density, inout Rng rng)
{
    sampled_density = -1.0;
    float density = pyramid_base_density(pos, cascade, view_cascade_corner(cascade), view_cascade_inv_edge(cascade));
    if (density <= 0.0)
        return pos;
    float4 u = rng.next4();
    float radius = 0.5 / (bench_extinction() * density);
    if ((bench.options.z & CLOUD_BENCH_VIEW_AVERAGE_CAP) != 0)
        radius = min(radius, view_cascade_edge(cascade));
    float3 drawn = pos + radius * pow(u.z, 1.0 / 3.0) * sample_sphere_uniform(u.xy);
    uint dc = view_cascade_of(drawn, near);
    if (dc >= bricks.size.y)
        return pos;
    uint d_word;
    float3 d_low;
    if (!brick_point_lookup(drawn, dc, view_brick_rows(dc), d_word, d_low))
        return pos;
    float d_dens = brick_point_density(drawn, dc, d_word, d_low);
    if (d_dens <= 0.0)
        return pos;
    cascade = dc;
    word = d_word;
    low = d_low;
    sampled_density = d_dens;
    return drawn;
}

// The view network's light at the points the march listed, ordered by cascade.
[shader("compute")]
[numthreads(POINT_GROUP_THREADS, 1, 1)]
void view_network_points(uint3 group: SV_GroupID, uint index: SV_GroupIndex)
{
    load_view_network_shared(index, POINT_GROUP_THREADS, brick_cursor[CURSOR_PENDING_REMAINING]);

    uint tid = (group.y * POINT_GROUP_ROW + group.x) * POINT_GROUP_THREADS + index;
    if (tid >= bench_point_count[4])
        return;
    uint at = bench_point_order[tid];
    uint4 listed = bench_points[at];
    float3 pos = asfloat(listed.xyz);
    uint pixel = listed.w >> POINT_CASCADE_BITS;
    float3 view = camera_direction(float2(pixel % bench.render.x, pixel / bench.render.x) + 0.5 + bench.jitter.xy, float2(bench.render.xy));
    float3 radiance = 0.0;
    uint near = listed.w & ((1u << POINT_CASCADE_BITS) - 1);
    uint c = view_cascade_of(pos, near);
    uint word = 0;
    float3 low = 0.0;
    if (c < bricks.size.y && brick_point_lookup(pos, c, view_brick_rows(c), word, low))
    {
        float density = -1.0;
        if ((bench.options.z & CLOUD_BENCH_VIEW_AVERAGE) != 0)
        {
            Rng rng = Rng(uint2(pixel, at), bench.render.z + frame.frame.w);
            pos = averaged_point(pos, near, c, word, low, density, rng);
        }
        if (density < 0.0)
            density = brick_point_density(pos, c, word, low);
        uint slot = word >> BRICK_SLOT_SHIFT;
        float sun_l1 = dot(abs(frame.sun_direction.xyz), 1.0);
        float towards = slot != 0 ? traced_depth_of_fast(slot - 1, c, low, view_cascade_edge(c), pos, sun_l1, traced_inv_texels())
            : -log(max(cascade_shadow(c, pos, view_sun_shadow_band()), 1e-6)) / (1.0 - cloud_phase_mean_cosine(true));
        float past = max(sun_ray_depth(c, pos) - towards, 0.0);
        float onward = asfloat(bench_pixel_points[3 * pixel + 2][at - bench_pixel_points[3 * pixel + 1].y]);
        radiance = view_light_radiance(index, pos, view, c, towards, past, onward, density);
    }
    bench_points[at] = uint4(asuint(radiance), 0);
}

// The view network's approximation of the pixel: the march's radiance and its points'
// light, each point standing for its share of the view's opacity, through the air.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void view_network_gather(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = approximation_ray(thread.xy);
    if (!ray.s.valid)
        return;
    float4 phases = step_phases(ray.s.pixel, bench.render.z + frame.frame.w, ray.s.rng);
    uint pixel = ray.s.pixel.y * bench.render.x + ray.s.pixel.x;
    uint4 marched = bench_pixel_points[3 * pixel];
    uint4 points = bench_pixel_points[3 * pixel + 1];
    // Full opacity shares weigh 1 / shares each; the last partial share's point weighs
    // exactly the opacity left over, so thin cloud never drops to no point or jumps a share.
    uint count = points.z & 15u;
    uint n_full = points.z >> 4u;
    float share = 1.0 / float(clamp(bench.detail.w, 1, VIEW_NETWORK_POINTS_MAX));
    float tail_w = asfloat(points.w);
    float3 lit = 0.0;
    for (uint k = 0; k < count; k++)
        lit += (k < n_full ? share : tail_w) * asfloat(bench_points[points.y + k].xyz);
    float3 radiance = asfloat(marched.xyz) + lit;
    float transmittance = asfloat(marched.w);
    float depth = asfloat(points.x);
    radiance = Light().through_air(ray.dir, radiance, float3(transmittance), depth, phases.z);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - transmittance);
    bench_depth[ray.s.pixel] = depth;
}

// The approximation by the sphere light. The rescaled medium counts the light the
// cloud scatters into its forward peak as passing straight on, so what it lets through
// is the sky behind the pixel; the coverage is the whole extinction's.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void sphere_light_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = approximation_ray(thread.xy);
    if (!ray.s.valid)
        return;
    float4 phases = step_phases(ray.s.pixel, bench.render.z + frame.frame.w, ray.s.rng);
    LightMarch march = LightMarch(ray.dir, phases.y);
    float depth = march_bricks(march, ray.pos, ray.dir, phases.x, ray.s.rng);
    float3 radiance = march.light.through_air(ray.dir, march.radiance, float3(march.transmittance), depth, phases.z);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - exp(-march.view_depth));
    bench_depth[ray.s.pixel] = depth;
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
    CameraRay ray = CameraRay(thread.xy, frame.frame.yz, 0, false, float2(0.0));
    if (!ray.s.valid)
        return;
    Light light = Light();
    float depth = brick_optical_depth(ray.pos, ray.dir, 0, bench_extinction(), FLOAT_MAX, PREVIEW_DEPTH_MAX, 0.5);
    float3 white = light.sun / PI + light.sky_radiance(float3(0.0, 1.0, 0.0));
    float3 shown = lerp(light.through_air(ray.dir, 0.0, 1.0, -1.0, 0.5), white, 1.0 - exp(-depth));
    accum[ray.s.pixel] = float4(shown * float(frame.frame.x + 1), 1.0);
}

static const float3 REC709_LUMINANCE = float3(0.2126, 0.7152, 0.0722);

// The cascades' colours from the first on, warm to cool, and their swatches' edge,
// the gap between them and their margin from the image's bottom left corner, in
// pixels.
static const float3 CASCADE_COLOURS[8] = {
    float3(1.0, 0.05, 0.05), float3(1.0, 0.35, 0.02), float3(0.9, 0.85, 0.05), float3(0.1, 0.8, 0.1),
    float3(0.05, 0.75, 0.85), float3(0.1, 0.25, 1.0), float3(0.55, 0.1, 1.0), float3(1.0, 0.4, 0.75),
};
static const uint SWATCH_PIXELS = 24;
static const uint SWATCH_GAP = 4;
static const uint SWATCH_MARGIN = 16;

// Which of `count` swatches along the image's bottom left corner `pixel` lies on, if
// any.
bool swatch_at(uint2 pixel, uint count, out uint swatch)
{
    int2 from = int2(pixel) - int(SWATCH_MARGIN);
    swatch = uint(from.x) / (SWATCH_PIXELS + SWATCH_GAP);
    return all(from >= 0) && from.y < int(SWATCH_PIXELS) && swatch < count && uint(from.x) % (SWATCH_PIXELS + SWATCH_GAP) < SWATCH_PIXELS;
}

// The clouds coloured by the cascade whose bricks the view reads them from, over the
// sky by their opacity, as bright as the preview's white; the cascades' swatches from
// the first on lie along the image's bottom left corner.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void cascades_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, frame.frame.yz, 0, false, float2(0.0));
    if (!ray.s.valid)
        return;
    Light light = Light();
    float white = dot(light.sun / PI + light.sky_radiance(float3(0.0, 1.0, 0.0)), REC709_LUMINANCE);
    uint swatch;
    if (swatch_at(ray.s.pixel, bricks.size.y, swatch))
    {
        accum[ray.s.pixel] = float4(white * CASCADE_COLOURS[swatch % 8] * float(frame.frame.x + 1), 1.0);
        return;
    }
    float extinction = bench_extinction();
    float3 colour = 0.0;
    float transmittance = 1.0;
    for (BrickWalk walk = BrickWalk(ray.pos, ray.dir, 0.0, 0); walk.active() && transmittance > bench.medium.z; walk.advance())
    {
        if (walk.air())
            continue;
        float opacity = 1.0 - exp(-walk.optical_depth(FLOAT_MAX, extinction, -log(transmittance), 0.5));
        colour += transmittance * opacity * CASCADE_COLOURS[walk.cascade % 8];
        transmittance *= 1.0 - opacity;
    }
    float3 shown = transmittance * light.through_air(ray.dir, 0.0, 1.0, -1.0, 0.5) + white * colour;
    accum[ray.s.pixel] = float4(shown * float(frame.frame.x + 1), 1.0);
}
// The classes view's colours, humilis, mediocris and congestus; the parts view's, a
// cumulus's base, then its towers by kind (TOWER_*); and either's for a cloud of no
// class or part, as a sky not of cumulus has.
static const float3 CLASS_COLOURS[3] = { float3(0.2, 0.8, 0.15), float3(0.1, 0.35, 1.0), float3(0.9, 0.15, 0.75) };
static const float3 PART_COLOURS[5] = { float3(0.55), float3(0.05, 0.75, 0.6), float3(1.0, 0.3, 0.05), float3(1.0, 0.8, 0.05), float3(0.95, 0.35, 0.65) };
static const float3 UNCLASSED_COLOUR = float3(0.55);

// The colour of the sphere nearest `point` of those the cells of brick `brick` of
// `cascade` list, by its cloud's class or, where `parts`, by its part.
float3 nearest_colour(float3 point, uint cascade, uint3 brick, bool parts)
{
    float nearest = FLOAT_MAX;
    uint found = 0;
    for (uint level = 0; level < LIST_LEVELS; level++)
    {
        uint list = list_start(list_heads[list_cell(cascade, level, brick >> level)]);
        for (uint k = 0; k < list_spheres[list]; k++)
        {
            uint index = list_spheres[list + 1 + k];
            float4 sphere = cloud_spheres[index];
            float gap = distance(point, sphere.xyz) - sphere.w;
            if (gap < nearest)
            {
                nearest = gap;
                found = index;
            }
        }
    }
    if (nearest == FLOAT_MAX || !sky_cumulus())
        return UNCLASSED_COLOUR;
    if (!parts)
        return CLASS_COLOURS[min(uint(cloud_records[found / CLOUD_SPHERES_MAX].shape.y), 2u)];
    return sphere_parts[found].w != SPHERE_TOWER ? PART_COLOURS[0] : PART_COLOURS[1 + min(uint(sphere_towers[found].w), 3u)];
}

// A cumulus sky's clouds coloured flat, as the cascades view colours them, by the
// class or the part of the sphere nearest the middle of each brick's stretch of the
// ray; the colours' swatches in order along the image's bottom left corner.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void parts_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, frame.frame.yz, 0, false, float2(0.0));
    if (!ray.s.valid)
        return;
    Light light = Light();
    float white = dot(light.sun / PI + light.sky_radiance(float3(0.0, 1.0, 0.0)), REC709_LUMINANCE);
    bool parts = bench.options.x == CLOUD_BENCH_VIEW_PARTS;
    uint swatch;
    if (swatch_at(ray.s.pixel, parts ? 5 : 3, swatch))
    {
        accum[ray.s.pixel] = float4(white * (parts ? PART_COLOURS[swatch] : CLASS_COLOURS[swatch]) * float(frame.frame.x + 1), 1.0);
        return;
    }
    float extinction = bench_extinction();
    float3 colour = 0.0;
    float transmittance = 1.0;
    for (BrickWalk walk = BrickWalk(ray.pos, ray.dir, 0.0, 0); walk.active() && transmittance > bench.medium.z; walk.advance())
    {
        if (walk.air())
            continue;
        float opacity = 1.0 - exp(-walk.optical_depth(FLOAT_MAX, extinction, -log(transmittance), 0.5));
        float3 point = ray.pos + 0.5 * (walk.start + walk.stop) * ray.dir;
        uint3 brick = uint3(floor((point - bricks.corners[walk.cascade].xyz) / brick_edge(walk.cascade)));
        colour += transmittance * opacity * nearest_colour(point, walk.cascade, brick, parts);
        transmittance *= 1.0 - opacity;
    }
    float3 shown = transmittance * light.through_air(ray.dir, 0.0, 1.0, -1.0, 0.5) + white * colour;
    accum[ray.s.pixel] = float4(shown * float(frame.frame.x + 1), 1.0);
}

// Tints of the error view at a factor of two too bright and too dark.
static const float3 BRIGHTER_TINT = float3(1.0, 0.15, 0.1);
static const float3 DARKER_TINT = float3(0.1, 0.35, 1.0);

// `texture` of the approximation's size at `at`, in its texels from their centres,
// bilinearly and clamped to its edges. A texel with no weight is left out rather than
// weighed by zero, so that at a texel's centre that texel is read alone and as it is.
float4 bilinear(RWTexture2D<float4> texture, float2 at)
{
    float2 size = float2(bench.render.xy);
    float2 inside = clamp(at, 0.0, size - 1.0);
    uint2 low = uint2(inside);
    uint2 high = min(low + 1, bench.render.xy - 1);
    float2 t = inside - float2(low);
    float4 bottom = stretch(texture[low], texture[uint2(high.x, low.y)], t.x);
    float4 top = stretch(texture[uint2(low.x, high.y)], texture[high], t.x);
    return stretch(bottom, top, t.y);
}

// Where the image's `pixel` centre lies in the approximation's texels, from their
// centres: on a texel's centre at the image's size.
float2 render_point(uint2 pixel)
{
    return (float2(pixel) + 0.5) * (float2(bench.render.xy) / float2(frame.frame.yz)) - 0.5;
}

// Whether the approximation's pixel moves with its cloud: one it hits at `depth` and
// covers by `coverage`, as `motion.w` asks.
bool moves_with_cloud(float depth, float coverage)
{
    return depth >= 0.0 && coverage >= bench.motion.w;
}

// Where the centre of the approximation's `pixel` was in the previous frame, from where
// it is now, its pixels. A point of cloud `depth` along the view was where the camera's
// move against the clouds leaves it; the sky is as far as a direction.
float2 motion_of(uint2 pixel, float depth, float coverage)
{
    float2 size = float2(bench.render.xy);
    float2 centre = float2(pixel) + 0.5;
    float3 dir = camera_direction(centre, size);
    float3 seen = moves_with_cloud(depth, coverage) ? depth * dir + bench.motion.xyz : dir;
    float ahead = dot(seen, bench.previous_forward.xyz);
    float half_height = bench.previous_forward.w;
    float2 plane = float2(dot(seen, bench.previous_right.xyz) / (half_height * bench.previous_right.w), dot(seen, bench.previous_up.xyz) / half_height) / ahead;
    return 0.5 * (plane + 1.0) * size - centre;
}

// The largest finite half float, past which DLSS's rgba16f colour would be infinite.
static const float HALF_MAX = 65504.0;

// DLSS's inputs for the approximation's pixel, this frame's alone, row 0 at the top: its
// colour, its reversed depth with the near plane a bench unit away, 0 on the sky (DLSS
// only compares depths, so where that plane lies is free), and its motion; and from the
// first thread, the exposure Post shows the image at.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void upscale_inputs_main(uint3 thread: SV_DispatchThreadID)
{
    if (all(thread.xy == 0))
        bench_dlss_exposure[uint2(0, 0)] = exp2(bench.exposure.x + ORIGINAL_ESTIMATOR_STOPS);
    uint2 pixel = thread.xy;
    if (any(pixel >= bench.render.xy))
        return;
    uint2 from_top = uint2(pixel.x, bench.render.y - 1 - pixel.y);
    float4 approximation = bench_approximation[pixel];
    float depth = bench_depth[pixel];
    bench_dlss_color[from_top] = float4(min(approximation.rgb, HALF_MAX), 1.0);
    float along = depth * dot(camera_direction(float2(pixel) + 0.5, float2(bench.render.xy)), frame.camera_forward.xyz);
    bench_dlss_depth[from_top] = moves_with_cloud(depth, approximation.a) ? min(1.0 / along, 1.0) : 0.0;
    float2 motion = motion_of(pixel, depth, approximation.a);
    bench_dlss_motion[from_top] = float2(motion.x, -motion.y);
}

// Keeps the approximation's mean for the next frame's reprojection view.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void keep_previous_main(uint3 thread: SV_DispatchThreadID)
{
    if (any(thread.xy >= bench.render.xy))
        return;
    bench_previous[thread.xy] = bench_approximation[thread.xy] / float(bench.samples.y);
}

float4 stretch(float4 near, float4 far, float t)
{
    return t > 0.0 ? lerp(near, far, t) : near;
}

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
    float4 approximation = bench.samples.y > 0 ? bilinear(bench_approximation, render_point(s.pixel)) / float(bench.samples.y) : float4(0.0);
    if (bench.render.w != 0)
        approximation.rgb = bench_upscaled[uint2(s.pixel.x, frame.frame.z - 1 - s.pixel.y)].rgb;
    // The approximation's pixel under the image's.
    uint2 under = min(uint2(render_point(s.pixel) + 0.5), bench.render.xy - 1);
    // What undoes Post's exposure, for the views of values rather than of light.
    float unexposed = exp2(-(bench.exposure.x + ORIGINAL_ESTIMATOR_STOPS));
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
    case CLOUD_BENCH_VIEW_DEPTH:
    {
        float depth = bench_depth[under];
        shown = (depth >= 0.0 ? 1.0 / (1.0 + depth * bench.origin.w / 1000.0) : 0.0) * unexposed;
        break;
    }
    case CLOUD_BENCH_VIEW_MOTION:
    {
        float depth = bench_depth[under];
        float coverage = bench_approximation[under].a / float(max(bench.samples.y, 1));
        float2 motion = motion_of(under, depth, coverage);
        shown = float3(0.5 + 0.5 * motion / (1.0 + abs(motion)), moves_with_cloud(depth, coverage) ? 1.0 : 0.0) * unexposed;
        break;
    }
    case CLOUD_BENCH_VIEW_REPROJECTION:
    {
        float4 current = bench_approximation[under] / float(max(bench.samples.y, 1));
        float2 motion = motion_of(under, bench_depth[under], current.a);
        shown = abs(current.rgb - bilinear(bench_previous, float2(under) + motion).rgb);
        break;
    }
    default:
        shown = approximation.a;
        break;
    }
    accum[s.pixel] = float4(shown * float(frame.frame.x + 1), 1.0);
}
