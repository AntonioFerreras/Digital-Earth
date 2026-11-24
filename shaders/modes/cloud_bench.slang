// The cloud bench (src/render/CloudBench.zig): volumes of cloud lit by the sun and
// the sky (modes/cloud_bench_sky.slang), rendered two ways into accumulations of
// their own, which `resolve_main` shows. The reference path-traces them exactly; the
// approximation takes all its light from the sphere-graph solve
// (clouds/sphere_graph.slang), or from `Octaves`, or marches the sun's single
// scattering alone. The droplets are grey, so paths carry one throughput.

import atmosphere.media;
import atmosphere.phase;
import clouds.bench_volume;
import clouds.sphere_graph;
import clouds.cloud_record;
import clouds.sphere_billows;
import clouds.sphere_light;
import clouds.sphere_pool;
import clouds.view_cells;
import common.constants;
import common.geometry;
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
// harmonics of the sky's radiance; the sky by direction, for the light; and the sky
// through the camera, for the background.
Texture2D<float4> bench_sun;
Texture2D<float4> bench_sky;
Texture2D<float4> bench_sky_view;
// modes/cloud_bench_sky.slang's `bench_sky_scatters_target`.
Texture3D<float4> bench_sky_scatters;
// src/render/BlueNoise.zig's tile.
Texture2D<float4> blue_noise;

// Of the approximation's march, in voxels: half a voxel, as the trilinear filter
// varies within one.
static const float MARCH_STEP_VOXELS = 0.5;

// Where along its length each of the approximation's steps is read, in [0, 1): with
// CLOUD_BENCH_BLUE_NOISE the blue noise tile at the pixel, shifted per accumulated
// sample by a step of the R4 sequence (Roberts 2018), so that the phases of a sample
// stay blue across the screen while a pixel's samples stratify; the shift wraps in
// 32-bit fixed point, which no sample count degrades. Without it, the hash.
float step_phase(uint2 pixel, uint sample, Rng rng)
{
    if ((bench.options.z & CLOUD_BENCH_BLUE_NOISE) == 0)
    {
        Rng hash = rng;
        return hash.next4().x;
    }
    uint2 size;
    blue_noise.GetDimensions(size.x, size.y);
    uint fixed = uint(blue_noise.Load(int3(pixel % size, 0)).x * 4294967295.0) + sample * PHASE_SAMPLE_SHIFT;
    return float(fixed >> 8u) * (1.0 / 16777216.0);
}
// 2^32 times the R4 sequence's first step.
static const uint PHASE_SAMPLE_SHIFT = 3518318545u;

// The light: the sun's irradiance and the sky's radiance, each unless it is off, and
// the direction towards the sun in the bench frame.
struct Light
{
    float3 sun;
    bool sky;
    float3 sun_direction;

    __init()
    {
        sun = (bench.options.z & CLOUD_BENCH_SUN) != 0 ? bench_sun.Load(int3(0, 0, 0)).rgb : float3(0.0);
        sky = (bench.options.z & CLOUD_BENCH_SKY) != 0;
        sun_direction = bench_sun_direction();
    }

    float3 sky_radiance(float3 dir)
    {
        return sky ? bench_sky.SampleLevel(linear_repeat_u, sky_uv(dir), 0.0).rgb : float3(0.0);
    }

    // The sky's radiance about `dir`, as its harmonics to order 3 smooth it.
    float3 sky_smoothed(float3 dir)
    {
        float3 radiance = 0.0;
        if (sky)
        {
            float basis[SH3_COUNT] = sh_basis<3>(dir);
            for (uint j = 0; j < SH3_COUNT; j++)
                radiance += basis[j] * bench_sun.Load(int3(1 + j, 0, 0)).rgb;
        }
        return max(radiance, 0.0);
    }

    // The sky's light that reaches the view along `dir` through optical depth `depth`
    // having scattered on the way, as the rescaled medium, of transmittance `rescaled`
    // there, takes it to pass straight on. The scatters are Poisson in the depth: each
    // count leaves the sky as `bench_sky_scatters` holds it, and those past its slices
    // only the harmonics' bands, each faded by its moments. The mean sky loses what the
    // rescaled medium scatters, which the fluence carries instead.
    float3 sky_forward(float3 dir, float depth, float rescaled)
    {
        if (!sky)
            return float3(0.0);
        static const uint BANDS = 4;
        float later[BANDS];
        // What the counts with a slice hold of each band, and its moment after them.
        float held[BANDS];
        float moments[BANDS];
        float poisson = exp(-depth);
        for (uint l = 0; l < BANDS; l++)
        {
            later[l] = cloud_phase_moment(l, true);
            held[l] = poisson;
            moments[l] = cloud_phase_moment(l, false);
        }
        float3 uvw = float3(sky_uv(dir), 0.0);
        float3 radiance = 0.0;
        for (uint n = 1; n < BENCH_SKY_SCATTERS; n++)
        {
            poisson *= depth / float(n);
            uvw.z = (float(n) + 0.5) / float(BENCH_SKY_SCATTERS);
            radiance += poisson * bench_sky_scatters.SampleLevel(linear_repeat_u, uvw, 0.0).rgb;
            for (uint l = 0; l < BANDS; l++)
            {
                held[l] += poisson * moments[l];
                moments[l] *= later[l];
            }
        }
        float basis[SH3_COUNT] = sh_basis<3>(dir);
        for (uint j = 0; j < SH3_COUNT; j++)
        {
            // Index l (l + 1) + m lies in band l = floor(sqrt(index)).
            uint l = uint(sqrt(float(j)));
            // Over every count: exp(-depth) sum depth^n / n! first later^(n - 1).
            float whole = exp(-depth) + cloud_phase_moment(l, false) / later[l] * (exp(-depth * (1.0 - later[l])) - exp(-depth));
            radiance += ((l == 0 ? rescaled : whole) - held[l]) * basis[j] * bench_sun.Load(int3(1 + j, 0, 0)).rgb;
        }
        return max(radiance, 0.0);
    }

    // The sky behind `pixel`, from the view's texels, a stride of pixels apart, by the
    // bicubic B-spline's four filtered fetches: bilinear creases over such a stride.
    float3 sky_background(uint2 pixel)
    {
        if (!sky)
            return float3(0.0);
        uint2 texels;
        bench_sky_view.GetDimensions(texels.x, texels.y);
        float2 size = float2(texels);
        CubicTaps<2> taps = CubicTaps<2>((float2(pixel) + 0.5) / float2(frame.frame.yz) * size - 0.5, size);
        float3 radiance = 0.0;
        for (uint lobe = 0; lobe < 4; lobe++)
        {
            bool2 up = bool2((lobe & 1) != 0, (lobe & 2) != 0);
            float2 weight = select(up, taps.g1, taps.g0);
            radiance += weight.x * weight.y * bench_sky_view.SampleLevel(linear_clamp, select(up, taps.upper, taps.lower), 0.0).rgb;
        }
        return radiance;
    }
};

// Of `light`'s (phi, F), the radiance scattered towards `towards` per unit scattering
// coefficient by a phase of first moment `g`, by the M1 closure: of the non-negative
// radiance distributions with that fluence and flux, a von Mises-Fisher lobe about F.
// Scattering keeps it one and multiplies its mean cosine |F| / phi by g, as convolution
// on the sphere multiplies first moments; Banerjee et al. 2005 invert the mean cosine
// to the concentration. Where the light is barely directional it is P1's radiance.
float closure_radiance(float4 light, float3 towards, float g)
{
    if (!(light.x > 0.0))
        return 0.0;
    float flux = length(light.yzw);
    // No such lobe has |F| above phi, which a solve's gradient may give.
    float mean_cosine = clamp(g * flux / light.x, -MEAN_COSINE_MAX, MEAN_COSINE_MAX);
    float cos_theta = flux > 0.0 ? sign(mean_cosine) * dot(light.yzw, towards) / flux : 0.0;
    float a = abs(mean_cosine);
    float kappa = a * (3.0 - a * a) / (1.0 - a * a);
    float lobe = kappa > KAPPA_ISOTROPIC ? kappa / (2.0 * PI * (1.0 - exp(-2.0 * kappa))) * exp(kappa * (cos_theta - 1.0))
                                         : 1.0 / (4.0 * PI);
    return light.x * lobe;
}

static const float MEAN_COSINE_MAX = 0.99;
// Below it the lobe is isotropic to float precision.
static const float KAPPA_ISOTROPIC = 1e-4;

// `light`'s (phi, F) scattered along `-dir` per unit scattering coefficient through a
// phase of first moment `g`, which alone sees its flux: by `closure_radiance`, or with
// CLOUD_BENCH_P1_CLOSURE by P1, (phi + 3 g F . -dir) / 4 pi, which falls below zero
// where the light is strongly directional.
float scattered_radiance(float4 light, float3 dir, float g)
{
    if ((bench.options.z & CLOUD_BENCH_P1_CLOSURE) != 0)
        return max(light.x - 3.0 * g * dot(light.yzw, dir), 0.0) / (4.0 * PI);
    return closure_radiance(light, -dir, g);
}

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
        dir = bench_direction(camera_direction(float2(thread) + (pixel_jitter ? s.rng.next4().xy : float2(0.5))));
        pos = to_bench(frame.camera_position.xyz);
    }
};

// Of the N volumes, a count fixed at compile time, which unrolls the tracking's loops.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void reference_main<let N : uint>(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, bench.samples.x, true);
    if (!ray.s.valid)
        return;
    Light light = Light();
    float3 sun = light.sun_direction;
    float3 pos = ray.pos;
    float3 dir = ray.dir;
    float3 radiance = 0.0;
    for (uint bounce = 0; bounce < bench.options.y; bounce++)
    {
        float t = sample_collision_volumes(pos, dir, FLOAT_MAX, N, ray.s.rng);
        if (t < 0.0)
        {
            radiance += bounce == 0 ? light.sky_background(ray.s.pixel) : light.sky_radiance(dir);
            break;
        }
        pos += t * dir;
        bool reduce_peak = bounce > 0;
        if (any(light.sun > 0.0))
            radiance += light.sun * cloud_phase(dot(dir, sun), reduce_peak) * transmittance_volumes(pos, sun, N, ray.s.rng);
        dir = sample_cloud_phase(ray.s.rng.next4().xyz, dir, reduce_peak);
    }
    float3 sum = bench.samples.x == 0 ? float3(0.0) : bench_reference[ray.s.pixel].rgb;
    bench_reference[ray.s.pixel] = float4(sum + (all(isfinite(radiance)) ? radiance : float3(0.0)), 1.0);
}

// The sun's light scattered at `pos` by `phase`, per unit of the sun's, its march's
// steps read `offset` along. The march towards the sun stops where what it drops, the
// phase over the isotropic one times exp(-depth), is below exp(-bench.medium.w): the
// forward peak would show a cut at a fixed depth.
float sun_scattering(float3 pos, float3 sun, float phase, float offset, uint count)
{
    float depth_max = bench.medium.w + log(max(4.0 * PI * phase, 1.0));
    return phase * exp(-optical_depth_volumes(pos, sun, FLOAT_MAX, 1.0, depth_max, uint(bench.march.z), count, offset));
}

// What a march along the view gathers: `march_view` steps it through the cloud.
interface IViewMarch
{
    bool active();
    // The optical depth it has attenuated by so far, with which its steps lengthen.
    float depth();
    // A step of length `dt` at `position`, of extinction `extinction` > 0.
    [mutating]
    void step(float3 position, float extinction, float dt, inout Rng rng);
};

// Steps `march` along the ray through the first `count` volumes, each step read
// `phase` of its length along.
void march_view<M : IViewMarch>(inout M march, float3 pos, float3 dir, float phase, uint count, inout Rng rng)
{
    float voxel = finest_voxel(count);
    float step = MARCH_STEP_VOXELS * voxel;
    float step_max = bench.march.w * voxel;
    uint level = uint(bench.march.y);

    // The ray in intervals between the boxes' boundaries: inside one box the march
    // walks its volume's majorant cells, inside several it steps evenly through all.
    for (BoxInterval interval = BoxInterval(pos, dir, 0.0, count); interval.end < FLOAT_MAX && march.active();
         interval = BoxInterval(pos, dir, interval.end, count))
    {
        if (interval.inside == 1)
        {
            BenchVolume volume = BenchVolume(interval.first);
            float3 local_pos = volume.local(pos);
            float3 local_dir = volume.local_direction(dir);
            for (MajorantWalk walk = MajorantWalk(volume, local_pos, local_dir, interval.start, interval.end, level);
                 walk.active() && march.active(); walk.advance(volume))
            {
                if (!(walk.majorant > 0.0))
                    continue;
                uint step_count;
                float dt;
                walk.steps(step, step_max, march.depth(), bench.march.x, step_count, dt);
                for (uint i = 0; i < step_count && march.active(); i++)
                {
                    float t = walk.start + (float(i) + phase) * dt;
                    float extinction = volume.extinction_cubic(local_pos + t * local_dir);
                    if (extinction > 0.0)
                        march.step(pos + t * dir, extinction, dt, rng);
                }
            }
        }
        else if (interval.inside > 1)
        {
            // No one walk bounds the volumes' summed extinction, so the steps are the
            // shortest the walks take.
            uint step_count;
            float dt;
            march_steps(interval.end - interval.start, FLOAT_MAX, step, step_max, 0.0, bench.march.x, step_count, dt);
            for (uint i = 0; i < step_count && march.active(); i++)
            {
                float3 position = pos + (interval.start + (float(i) + phase) * dt) * dir;
                float extinction = 0.0;
                for (uint index = 0; index < count; index++)
                {
                    BenchVolume volume = BenchVolume(index);
                    float3 q = volume.local(position);
                    // As the walks skip cells that hold none.
                    if (volume.contains(q) && volume.majorant(uint3((q - volume.grid_min) / volume.cell_length), 0) > 0.0)
                        extinction += volume.extinction_cubic(q);
                }
                if (extinction > 0.0)
                    march.step(position, extinction, dt, rng);
            }
        }
    }
}

// Wrenninge, Kulla and Lundqvist 2013's octaves ("Oz: The Great and Volumetric") for
// a view: each light scattered `count` times over, octave i with its optical depth to
// the point times a^i, a share b^i, and a Henyey-Greenstein lobe of eccentricity c^i g,
// g the phase's mean cosine (a, b, c: bench.octaves.yzw), so that light scattered many
// times arrives from about its source, spread wider and attenuated less the more it has
// scattered. Octave 0 is single scattering, by the phase itself.
struct Octaves
{
    uint count;
    float scales[OCTAVES_MAX];
    // Per unit of the sun's irradiance: each octave's share times its lobe at the angle
    // between the sun's light and the view's.
    float sun[OCTAVES_MAX];
    // Each octave's share times the sky's radiance through its lobe about the view: the
    // sky's harmonics to order 3, each band times the lobe's Legendre moment.
    float3 sky[OCTAVES_MAX];
    // Past these depths every octave's term is below exp(-bench.medium.w) of what an
    // isotropic scatter of unattenuated light gives, the deepest of them deciding.
    float sun_depth_max;
    float sky_depth_max;

    __init(float3 dir, Light light, float single_phase, bool on)
    {
        count = on ? min(uint(bench.octaves.x), OCTAVES_MAX) : 0;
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
        for (uint i = 0; i < OCTAVES_MAX; i++)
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
            scale *= bench.octaves.y;
            share *= bench.octaves.z;
            eccentricity *= bench.octaves.w;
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

// src/viewer/Panel.zig's `bench_octaves` holds the count below it.
static const uint OCTAVES_MAX = 16;

// The direction out of the cloud through `pos`, along which the octaves take the
// sky's light to arrive: from the centre of the box of the volume that holds `pos`,
// the first of `count` that does.
float3 outwards(float3 pos, uint count)
{
    for (uint index = 0; index < count; index++)
    {
        BenchVolume volume = BenchVolume(index);
        if (volume.contains(volume.local(pos)))
            return normalize(pos - volume.bench_position(volume.grid_min + 0.5 * volume.grid_extent));
    }
    return float3(0.0, 1.0, 0.0);
}

// The approximation's march along the view through the first `count` volumes: what
// it has gathered so far, and what each step adds.
struct ViewMarch : IViewMarch
{
    uint count;
    Light light;
    bool sun_shines;
    float single_phase;
    // With a count, the sun's and the sky's light at every order, in place of the
    // sun's single scattering.
    Octaves octaves;
    float3 radiance;
    float transmittance;

    bool active()
    {
        return transmittance > bench.medium.z;
    }

    float depth()
    {
        return -log(transmittance);
    }

    [mutating]
    void step(float3 position, float extinction, float dt, inout Rng rng)
    {
        float step_depth = extinction * dt;
        float weight = extinction * transmittance * step_integral(step_depth) * dt;
        if (octaves.count > 0)
        {
            float2 offsets = rng.next4().xy;
            uint level = uint(bench.march.z);
            if (sun_shines)
                radiance += weight * light.sun * octaves.sun_light(optical_depth_volumes(position, light.sun_direction, FLOAT_MAX, 1.0, octaves.sun_depth_max, level, count, offsets.x));
            if (light.sky)
                radiance += weight * octaves.sky_light(optical_depth_volumes(position, outwards(position, count), FLOAT_MAX, 1.0, octaves.sky_depth_max, level, count, offsets.y));
        }
        else if (sun_shines)
            radiance += weight * light.sun * sun_scattering(position, light.sun_direction, single_phase, rng.next4().x, count);
        transmittance *= exp(-step_depth);
    }
};

[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void approximation_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, bench.samples.y, false);
    if (!ray.s.valid)
        return;
    float3 pos = ray.pos;
    float3 dir = ray.dir;
    float phase = step_phase(ray.s.pixel, bench.samples.y + frame.frame.w, ray.s.rng);
    // The count is read at run time: compiled for a constant one the march runs
    // slower.
    uint count = bench.volume_count.x;
    ViewMarch march;
    march.count = count;
    march.light = Light();
    march.sun_shines = any(march.light.sun > 0.0);
    march.single_phase = cloud_phase(dot(dir, march.light.sun_direction), false);
    bool octaves = bench.options.y > 1 && (bench.options.z & CLOUD_BENCH_OCTAVES) != 0;
    march.octaves = Octaves(dir, march.light, march.single_phase, octaves);
    march.radiance = 0.0;
    march.transmittance = 1.0;
    march_view(march, pos, dir, phase, count, ray.s.rng);
    float3 radiance = march.radiance + march.transmittance * march.light.sky_background(ray.s.pixel);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - march.transmittance);
}

// The march along the view through the clouds as their spheres (`spheres_main`): what
// it has gathered so far, and what each step adds.
struct SphereMarch
{
    Light light;
    bool sun_shines;
    float single_phase;
    Octaves octaves;
    float3 radiance;
    float transmittance;

    bool active()
    {
        return transmittance > bench.medium.z;
    }

    float depth()
    {
        return -log(transmittance);
    }

    // A step of length `dt` and extinction `extinction` > 0, at optical depths
    // `sun_depth` from the sun and `sky_depth` from the cloud's surface.
    [mutating]
    void step(float extinction, float dt, float sun_depth, float sky_depth)
    {
        float step_depth = extinction * dt;
        float weight = extinction * transmittance * step_integral(step_depth) * dt;
        if (octaves.count > 0)
        {
            if (sun_shines)
                radiance += weight * light.sun * octaves.sun_light(sun_depth);
            if (light.sky)
                radiance += weight * octaves.sky_light(sky_depth);
        }
        else if (sun_shines)
            radiance += weight * light.sun * single_phase * exp(-sun_depth);
        transmittance *= exp(-step_depth);
    }
};

// The spheres one ray's march holds at a time. Where a ray meets more within a slice
// the march takes the slice in shorter stretches, halving their length until a stretch
// holds no more than these, HALVINGS_MAX times a slice at most: past that a stretch
// keeps the spheres the ray spends longest in, and the rest go unseen. Halving costs
// a pass over the cell's list each time, far more than holding more spheres does.
static const uint HITS_MAX = 64;
static const uint HALVINGS_MAX = 6;
// The union's surface fades over the edge of a voxel of the volumes, which the
// reference reads, so that the two show one cloud.
static const float SURFACE_BLUR = 0.2;
// A step's optical depth where the view has attenuated by none, as the volumes'
// march paces its own, before `bench.march.x` lengthens it.
static const float STEP_DEPTH = 0.25;

// The clouds as the union of their spheres (clouds/sphere_pool.slang), with no
// volume: the ray walks its tile's cells (clouds/view_cells.slang) from the nearest
// out, and within each marches the stretch its spheres cover, billows and all. A
// step's density is the union's of the spheres as their clouds' billows displace them
// (clouds/sphere_billows.slang), read only where no sphere settles the step without
// them; its optical depth from the sun is the tables' of the smooth spheres that hold
// it, weighted by how deep each holds it.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void spheres_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, bench.samples.y, false);
    if (!ray.s.valid)
        return;
    float phase = step_phase(ray.s.pixel, bench.samples.y + frame.frame.w, ray.s.rng);
    SphereMarch march;
    march.light = Light();
    march.sun_shines = any(march.light.sun > 0.0);
    march.single_phase = cloud_phase(dot(ray.dir, march.light.sun_direction), false);
    march.octaves = Octaves(ray.dir, march.light, march.single_phase, bench.options.y > 1);
    march.radiance = 0.0;
    march.transmittance = 1.0;
    SunFrame sun_frame = SunFrame(march.light.sun_direction);
    bool billow_shade = (bench.options.z & CLOUD_BENCH_BILLOW_SHADE) != 0;
    float extinction = bench.medium.x * bench.origin.w;
    float spread = ray.s.pixel_spread();
    uint2 tile = ray.s.pixel / cells.size.w;
    // The ray is inside the clouds up to here at least, by the last point read.
    float solid_until = 0.0;
    // How long the ray spends, within a stretch, in each of the spheres it holds.
    float stays[HITS_MAX];
    for (uint h = 0; h < HITS_MAX; h++)
        stays[h] = 0.0;
    for (uint slice = 0; slice < cells.size.z && march.active(); slice++)
    {
        CellList list = CellList(cell_index(tile, slice));
        if (list.count == 0)
            continue;
        float2 span = slice_span(slice);
        // No finer than a pixel shows there.
        float blur = max(SURFACE_BLUR, span.x * spread);
        uint indices[HITS_MAX];
        float4 spheres[HITS_MAX];
        // Where each one's surface may lie once displaced (clouds/sphere_pool.slang).
        float2 bands[HITS_MAX];
        float from = span.x;
        // The longest stretch the slice is still taken in, and how often it was halved.
        float width = FLOAT_MAX;
        uint halvings = 0;
        while (from < span.y && march.active())
        {
            // The stretch from `from` that the march takes next, and within it where the
            // ray's spheres begin and end.
            float to = min(from + width, span.y);
            uint count;
            float start;
            float stop;
            while (true)
            {
                count = 0;
                start = to;
                stop = from;
                bool full = false;
                for (uint k = 0; k < list.count; k++)
                {
                    uint index = view_lists[list.first + k];
                    float4 sphere = cloud_spheres[index];
                    float2 band = sphere_bands[index];
                    float2 hit = ray_sphere(ray.pos - sphere.xyz, ray.dir, max(sphere.w + band.y + 0.5 * blur, 0.0));
                    if (hit.y <= from || hit.x >= to)
                        continue;
                    float2 within = float2(max(hit.x, from), min(hit.y, to));
                    start = min(start, within.x);
                    stop = max(stop, within.y);
                    uint place = count;
                    if (count == HITS_MAX)
                    {
                        full = true;
                        // In place of the one the ray spends least time in, if less.
                        place = 0;
                        for (uint h = 1; h < HITS_MAX; h++)
                            place = stays[h] < stays[place] ? h : place;
                        if (stays[place] >= within.y - within.x)
                            continue;
                    }
                    else
                        count++;
                    indices[place] = index;
                    spheres[place] = sphere;
                    bands[place] = band;
                    stays[place] = within.y - within.x;
                }
                if (!full || halvings == HALVINGS_MAX)
                    break;
                halvings++;
                to = 0.5 * (start + stop);
                width = to - from;
            }
            float t = start;
            while (t < stop && march.active())
            {
                float dt = min(max(STEP_DEPTH * (1.0 + march.depth()) / (bench.march.x * extinction), t * spread), stop - t);
                float at = t + phase * dt;
                float3 pos = ray.pos + at * ray.dir;
                // How deep the smooth union holds the point, and by which sphere; how
                // near the displaced union's surface is, negative inside it, as far as
                // the spheres settle that with no billow read; and how far the point is
                // from where any sphere's billows may reach.
                float deepest = -FLOAT_MAX;
                uint holder = 0;
                float chord = 0.0;
                float weight = 0.0;
                // The sphere whose displaced surface was read nearest the point.
                uint owner = HITS_MAX;
                float nearest = FLOAT_MAX;
                float clear = FLOAT_MAX;
                // How deep inside the displaced union the point is, at least.
                float inside = 0.0;
                bool settled = false;
                for (uint h = 0; h < count; h++)
                {
                    float held = spheres[h].w - distance(pos, spheres[h].xyz);
                    if (held > deepest)
                    {
                        deepest = held;
                        holder = h;
                    }
                    if (held > 0.0 && march.sun_shines)
                    {
                        float2 parts = sun_chord(indices[h], spheres[h], pos, sun_frame);
                        chord += held * (max(parts.x, 0.0) + parts.y);
                        weight += held;
                    }
                    float gap = -held;
                    if (gap < bands[h].x - 0.5 * blur)
                    {
                        settled = true;
                        nearest = min(nearest, gap - bands[h].x);
                        inside = max(inside, bands[h].x - gap);
                    }
                    else if (gap > bands[h].y + 0.5 * blur)
                        clear = min(clear, gap - bands[h].y - 0.5 * blur);
                }
                if (at < solid_until)
                {
                    settled = true;
                    nearest = min(nearest, at - solid_until - 0.5 * blur);
                }
                // Whether the point lies where some sphere's billows may reach.
                bool banded = false;
                // The sphere that holds the point deepest is read first: where its
                // displaced surface holds the point, no other is read.
                for (uint n = 0; n < count && !settled; n++)
                {
                    uint h = n == 0 ? holder : n <= holder ? n - 1 : n;
                    float gap = distance(pos, spheres[h].xyz) - spheres[h].w;
                    // Past its band, or farther than a surface already read even were
                    // it displaced the most.
                    if (gap < bands[h].x - 0.5 * blur || gap - bands[h].y > min(nearest, 0.5 * blur))
                        continue;
                    banded = true;
                    if (bands[h].y > bands[h].x)
                    {
                        CloudRecord cloud = cloud_records[indices[h] / CLOUD_SPHERES_MAX];
                        float fade = blur / cloud.place.w;
                        float4 sphere = float4(cloud.to_recipe(spheres[h].xyz), spheres[h].w / cloud.place.w);
                        float rest = billow_reach(1, cloud.seed.z);
                        float2 held_to = bands[h] / cloud.place.w + float2(rest, -rest);
                        float2 read = cloud.place.w * displaced_distance(cloud.to_recipe(pos), sphere, cloud.seed.x, billows_shown(cloud.seed.z, fade), fade, held_to);
                        inside = max(inside, -read.x / DISTANCE_SLACK - read.y);
                        gap = read.x;
                    }
                    if (gap < nearest)
                    {
                        nearest = gap;
                        owner = h;
                    }
                    // Inside one sphere's surface is inside the union.
                    settled = nearest < -0.5 * blur;
                }
                float next = t + dt;
                float density = saturate(0.5 - nearest / blur);
                solid_until = max(solid_until, at + inside - 0.5 * blur);
                if (density > 0.0)
                {
                    float sun_length = 0.0;
                    if (march.sun_shines)
                    {
                        // The sphere whose billow the point lies in or under, how far
                        // the sun's light has left to go in the smooth sphere, and
                        // through how much cloud past it.
                        uint local = owner < HITS_MAX ? owner : holder;
                        float inside = 0.0;
                        float ahead = 0.0;
                        if (weight > 0.0)
                        {
                            float2 parts = sun_chord(indices[local], spheres[local], pos, sun_frame);
                            inside = max(parts.x, 0.0);
                            ahead = parts.y;
                            sun_length = chord / weight;
                        }
                        else
                        {
                            // No smooth sphere holds the point, so no table is of its
                            // line. The sphere whose disc, as the sun sees it, the line
                            // crosses nearest the middle tells what cloud lies ahead, at
                            // least: all of it where the point lies before the sphere,
                            // and past the sphere what the table holds less what lies
                            // between the sphere and the point.
                            uint central = HITS_MAX;
                            float offset = 1.0;
                            for (uint h = 0; h < count; h++)
                            {
                                float2 across = sun_frame.across(pos - spheres[h].xyz);
                                float off = dot(across, across) / (spheres[h].w * spheres[h].w);
                                if (off < offset)
                                {
                                    offset = off;
                                    central = h;
                                }
                            }
                            if (central < HITS_MAX)
                            {
                                float2 parts = sun_chord(indices[central], spheres[central], pos, sun_frame);
                                float across_chord = 2.0 * spheres[central].w * sqrt(1.0 - offset);
                                ahead = parts.x > across_chord ? across_chord + parts.y : max(parts.x + parts.y, 0.0);
                            }
                            sun_length = ahead;
                        }
                        // With the billows' shade, the sun's light leaves a sphere as
                        // large as the billow at the point makes that one, by the
                        // distance to the displaced surface the step has read: longer
                        // or shorter than through the smooth sphere, less what other
                        // spheres cover past it anyway.
                        bool read = owner < HITS_MAX || weight == 0.0;
                        if (billow_shade && read && bands[local].y > bands[local].x)
                        {
                            float lift = distance(pos, spheres[local].xyz) - nearest - spheres[local].w;
                            float longer = max(sun_inside(spheres[local], pos, sun_frame, lift), 0.0) - inside;
                            sun_length = max(sun_length + (longer > 0.0 ? max(longer - ahead, 0.0) : min(longer + ahead, 0.0)), 0.0);
                        }
                    }
                    march.step(extinction * density, dt, extinction * sun_length, extinction * max(-nearest, 0.0));
                }
                else if (!banded)
                    // No billow reaches nearer than the nearest of the ray's spheres'
                    // bands. Within a band the step stays as it is: what a point reads
                    // as its distance to a displaced surface may be longer than the
                    // distance, and a step that long passes thin billows by.
                    next = max(next, t + clear);
                if (!(next > t))
                    break;
                t = next;
            }
            from = to;
        }
    }
    float3 radiance = march.radiance + march.transmittance * march.light.sky_background(ray.s.pixel);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - march.transmittance);
}

// The sphere-graph light's march along the view (clouds/sphere_graph.slang). The sun's
// beam through the rescaled medium, whose extinction is `share` of the cloud's,
// scatters isotropically there and fades through it on its way to the view; the
// forward series fades through the whole extinction. The solve's fluence scatters and
// fades as that beam does; or, with CLOUD_BENCH_GRAPH_CLOSURE, it scatters by the
// droplets' phase, which the solve's flux gives a direction to, and fades through the
// whole extinction less the phase's forward peak.
struct GraphMarch : IViewMarch
{
    Light light;
    float3 dir;
    // Of the cosine between the sun's light and the view's: `forward_single` and
    // `forward_angle`.
    float single_phase;
    float series_angle;
    float share;
    // The rescaled medium's extinction at unit density.
    float transport;
    bool closure;
    // With `closure` the view's scatter of the fluence splits into a forward peak, taken
    // as straight on with CLOUD_BENCH_FORWARD_PEAK, and a broad rest of this mean
    // cosine: light the peak scatters keeps to the view, which then attenuates at
    // (1 - peak) of the extinction.
    float peak;
    float broad_g;
    float3 radiance;
    // Through the rescaled medium.
    float transmittance;
    // What the fluence's light has faded by with `closure`.
    float closure_transmittance;
    // The optical depth along the view so far.
    float view_depth;

    bool active()
    {
        return transmittance > bench.medium.z;
    }

    float depth()
    {
        return -log(transmittance);
    }

    [mutating]
    void step(float3 position, float extinction, float dt, inout Rng rng)
    {
        float step_depth = share * extinction * dt;
        float rescaled = share * extinction * transmittance * step_integral(step_depth) * dt / (4.0 * PI);
        float4 gradient[3];
        float4 fluence = graph_fluence(position, transport, gradient);
        if (any(light.sun > 0.0))
        {
            // The optical depths towards the sun and on past the step, to the volumes'
            // ends both ways: the table reads either depth however deep.
            float2 offsets = rng.next4().xy;
            uint level = uint(bench.march.z);
            uint count = bench.volume_count.x;
            float2 depths = float2(optical_depth_volumes(position, light.sun_direction, FLOAT_MAX, 1.0, FLOAT_MAX, level, count, offsets.x),
                                   optical_depth_volumes(position, -light.sun_direction, FLOAT_MAX, 1.0, FLOAT_MAX, level, count, offsets.y));
            float sun_slope = -dot(float3(gradient[0].x, gradient[1].x, gradient[2].x), light.sun_direction);
            fluence.x += sun_correction(share * depths.x, share * depths.y, fluence.x, sun_slope / transport);
            float forward = forward_series(depths.x + view_depth + 0.5 * extinction * dt, single_phase, series_angle);
            radiance += light.sun * (rescaled * exp(-share * depths.x) + extinction * dt * forward);
        }
        fluence = max(fluence, 0.0);
        float4 scattered = rescaled * fluence;
        if (closure)
        {
            float closure_depth = (1.0 - peak) * extinction * dt;
            float weight = (1.0 - peak) * extinction * closure_transmittance * step_integral(closure_depth) * dt;
            // The diffusion's flux, -D grad phi with D = 1 / (3 transport).
            for (uint source = 0; source < 4; source++)
            {
                float3 flux = -float3(gradient[0][source], gradient[1][source], gradient[2][source]) / (3.0 * transport);
                scattered[source] = weight * scattered_radiance(float4(fluence[source], flux), dir, broad_g);
            }
            closure_transmittance *= exp(-closure_depth);
        }
        radiance += light.sun * scattered.x + scattered.yzw;
        transmittance *= exp(-step_depth);
        view_depth += extinction * dt;
    }
};

// What lies behind the cloud fades through the whole extinction; what the rescaled
// medium lets through beyond that is the sky the cloud scatters forward, which arrives
// from about the view's direction: as the sky's harmonics smooth it, or with
// CLOUD_BENCH_GRAPH_SKY_SCATTERS as the scatters blur it. With
// CLOUD_BENCH_GRAPH_CLOSURE the fluence carries the sky the cloud scatters, and what
// lies behind fades as the fluence's light does.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void sphere_graph_main(uint3 thread: SV_DispatchThreadID)
{
    CameraRay ray = CameraRay(thread.xy, bench.samples.y, false);
    if (!ray.s.valid)
        return;
    float phase = step_phase(ray.s.pixel, bench.samples.y + frame.frame.w, ray.s.rng);
    GraphMarch march;
    march.light = Light();
    march.dir = ray.dir;
    float cos_theta = dot(ray.dir, march.light.sun_direction);
    march.single_phase = forward_single(cos_theta);
    march.series_angle = forward_angle(cos_theta);
    march.share = 1.0 - cloud_phase_mean_cosine(true);
    march.transport = graph_transport();
    march.closure = (bench.options.z & CLOUD_BENCH_GRAPH_CLOSURE) != 0;
    bool forward_peak = (bench.options.z & CLOUD_BENCH_FORWARD_PEAK) != 0;
    march.peak = forward_peak ? cloud_phase_peak(false) : 0.0;
    march.broad_g = forward_peak ? cloud_phase_broad_mean_cosine(false) : cloud_phase_mean_cosine(false);
    march.radiance = 0.0;
    march.transmittance = 1.0;
    march.closure_transmittance = 1.0;
    march.view_depth = 0.0;
    march_view(march, ray.pos, ray.dir, phase, bench.volume_count.x, ray.s.rng);
    float behind = exp(-march.view_depth);
    float3 radiance = march.radiance;
    if (march.closure)
        radiance += march.closure_transmittance * march.light.sky_background(ray.s.pixel);
    else if ((bench.options.z & CLOUD_BENCH_GRAPH_SKY_SCATTERS) != 0)
        radiance += behind * march.light.sky_background(ray.s.pixel) + march.light.sky_forward(ray.dir, march.view_depth, march.transmittance);
    else
        radiance += behind * march.light.sky_background(ray.s.pixel) + (march.transmittance - behind) * march.light.sky_smoothed(ray.dir);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - behind);
}

// The preview's march: steps of this many voxels through cells of walk level 1, as
// far as an optical depth past which the cloud shows opaque.
static const float PREVIEW_STEP_VOXELS = 1.0;
static const float PREVIEW_DEPTH_MAX = 6.0;

// The volumes' density alone along the pixel's centre, white over the sky by its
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
    float depth = optical_depth_volumes(ray.pos, ray.dir, FLOAT_MAX, PREVIEW_STEP_VOXELS, PREVIEW_DEPTH_MAX, 1, bench.volume_count.x, STEP_MIDPOINT);
    float3 white = light.sun / PI + light.sky_radiance(float3(0.0, 1.0, 0.0));
    float3 shown = lerp(light.sky_background(ray.s.pixel), white, 1.0 - exp(-depth));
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
