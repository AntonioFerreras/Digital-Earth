// The cloud bench (src/render/CloudBench.zig): volumes of cloud lit by the sun and
// the sky (modes/cloud_bench_sky.slang), rendered two ways into accumulations of
// their own, which `resolve_main` shows. The reference path-traces them exactly; the
// approximation marches the sun's single scattering exactly, and takes the diffuse
// light, all but the sun's beam, which the view scatters into the high order scattering
// and the sky's single scattering, from the transfer probes over every volume
// (modes/cloud_bench_probes.slang) or from the MRPNN light's networks
// (clouds/mrpnn.slang); or it takes all its light from the sphere-graph solve
// (clouds/sphere_graph.slang), or from `Octaves`. The droplets are grey, so paths carry
// one throughput.

import atmosphere.media;
import atmosphere.phase;
import clouds.bench_volume;
import clouds.probe_field;
import clouds.mrpnn;
import clouds.sphere_density;
import clouds.sphere_graph;
import clouds.sphere_light;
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
// modes/cloud_bench_sky.slang's: the sky through the camera, for the background; the
// sky by direction, for the light, is clouds/mrpnn.slang's `bench_sky`.
Texture2D<float4> bench_sky_view;
// modes/cloud_bench_sky.slang's `bench_sky_scatters_target`.
Texture3D<float4> bench_sky_scatters;
// modes/cloud_bench_probes.slang's atlas of the probes' light at each leaf's corners.
Texture3D<float4> bench_probe_light;
// src/render/BlueNoise.zig's tile.
Texture2D<float4> blue_noise;

// Of the approximation's march, in voxels: half a voxel, as the trilinear filter
// varies within one.
static const float MARCH_STEP_VOXELS = 0.5;
// Half-width of the probe reads' tent offset, in finest spacings; a full spacing is a
// tricubic B-spline of the lattice, narrower keeps more of its detail.
static const float PROBE_JITTER_SPACINGS = 0.5;

// The approximation's jitters, in [0, 1): with CLOUD_BENCH_BLUE_NOISE the blue noise
// tile at the pixel, shifted per accumulated sample by the R4 sequence (Roberts 2018)
// and per draw along the ray by another, so that every draw of a sample stays blue
// across the screen while a pixel's samples and a ray's draws stratify; the shifts
// wrap in 32-bit fixed point, which no sample count degrades. Without it, the hash.
struct Jitter
{
    uint4 fixed;
    Rng rng;
    bool blue;

    __init(uint2 pixel, uint sample, Rng rng)
    {
        this.rng = rng;
        blue = (bench.options.z & CLOUD_BENCH_BLUE_NOISE) != 0;
        uint2 size;
        blue_noise.GetDimensions(size.x, size.y);
        float4 texel = blue_noise.Load(int3(pixel % size, 0));
        fixed = uint4(texel * 4294967295.0) + sample * JITTER_SAMPLE_SHIFT;
    }

    [mutating]
    float4 next4()
    {
        if (!blue)
            return rng.next4();
        float4 value = float4(fixed >> 8u) * (1.0 / 16777216.0);
        fixed += JITTER_DRAW_SHIFT;
        return value;
    }
};
// 2^32 times the R4 sequence's steps, and the golden ratio's and R2's for the draws.
static const uint4 JITTER_SAMPLE_SHIFT = uint4(3518318545u, 2882110344u, 2360940464u, 1933992832u);
static const uint4 JITTER_DRAW_SHIFT = uint4(2654435769u, 3242174889u, 2447445413u, 3037000500u);

// A tent over (-1, 1) from a uniform draw, by its inverse distribution, which keeps a
// blue draw blue where the sum of two would not.
float3 tent(float3 u)
{
    return select(u < 0.5, sqrt(2.0 * u) - 1.0, 1.0 - sqrt(2.0 - 2.0 * u));
}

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
    // Noise in the probes may leave |F| above phi.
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

// The diffuse light at `pos`, from the probes, read where a tent of `u` offsets it with
// CLOUD_BENCH_PROBE_JITTER, or with CLOUD_BENCH_MRPNN from the networks, their stencil
// turned by `u.x`, as `scattered_radiance` scatters it along `-dir`.
float3 diffuse_radiance(float3 pos, float3 dir, float g, float3 u)
{
    float4 light[3];
    if ((bench.options.z & CLOUD_BENCH_MRPNN) != 0)
        mrpnn_light(pos, u.x, bench.volume_count.x, light);
    else
        probe_light(pos, u, light);
    float3 radiance;
    for (uint c = 0; c < 3; c++)
        radiance[c] = scattered_radiance(light[c], dir, g);
    return radiance;
}

// The probes' light at `pos`, interpolated over the corners of its leaf.
void probe_light(float3 pos, float3 u, out float4 light[3])
{
    for (uint c = 0; c < 3; c++)
        light[c] = 0.0;
    uint3 cells = bench.probe_cells.xyz;
    float3 spacing = bench.probe_spacing.xyz;
    if ((bench.options.z & CLOUD_BENCH_PROBE_JITTER) != 0)
        pos += tent(u) * PROBE_JITTER_SPACINGS * spacing;
    // Clamped to the outermost probes.
    float3 lattice = clamp((pos - bench.probe_origin.xyz) / spacing, 0.0, float3(cells));
    uint3 cell = min(uint3(lattice), cells - 1);
    uint leaf = probe_leaf(cell);
    if (leaf == NO_LEAF)
        return;
    uint level = leaf >> LEAF_SLOT_BITS;
    uint slot = leaf & ((1u << LEAF_SLOT_BITS) - 1);
    float3 within = (lattice - float3((cell >> level) << level)) / float(1u << level);
    uint3 size;
    bench_probe_light.GetDimensions(size.x, size.y, size.z);
    uint channel_depth = size.z / 3;
    uint2 leaves = size.xy / 2;
    // Between the leaf's texel centres the filter interpolates its corners exactly.
    float3 texel = 2.0 * float3(slot % leaves.x, slot / leaves.x % leaves.y, slot / (leaves.x * leaves.y)) + 0.5 + within;
    for (uint c = 0; c < 3; c++)
        light[c] = bench_probe_light.SampleLevel(linear_clamp, float3(texel.xy, float(c * channel_depth) + texel.z) / float3(size), 0.0);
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
        float t = sample_collision_volumes(pos, dir, FLOAT_MAX, N, ray.s.rng).x;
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

// The light scattered at `pos` along `-dir` per unit scattering coefficient that has
// scattered before, by one scatter followed exactly: towards a direction drawn from the
// phase, or from its broad part alone, so that the phase cancels, the light from the
// first collision, its sun single scattering marched and its diffuse light read, or the
// sky's radiance where there is none. The diffuse light read then has scattered twice
// before reaching `pos`, which varies far more slowly than once.
float3 gathered_radiance(Light light, float3 pos, float3 dir, bool broad, uint count, inout Rng rng)
{
    float3 u = rng.next4().xyz;
    float3 towards = broad ? sample_cloud_phase_broad(u, dir, false) : sample_cloud_phase(u, dir, false);
    float2 collided = sample_collision_volumes(pos, towards, FLOAT_MAX, count, rng);
    if (collided.x < 0.0)
        return light.sky_radiance(towards);
    float3 collision = pos + collided.x * towards;
    float3 radiance = diffuse_radiance(collision, towards, cloud_phase_mean_cosine(true), rng.next4().xyz);
    if (any(light.sun > 0.0))
        radiance += light.sun * sun_scattering(collision, light.sun_direction, cloud_phase(dot(towards, light.sun_direction), true), rng.next4().x, count);
    return radiance;
}

// What a march along the view gathers: `march_view` steps it through the cloud.
interface IViewMarch
{
    bool active();
    // The optical depth it has attenuated by so far, with which its steps lengthen.
    float depth();
    // A step of length `dt` at `position`, of extinction `extinction` > 0; a read of
    // the diffuse light there takes its jitters from `jitter`.
    [mutating]
    void step(float3 position, float extinction, float dt, inout Jitter jitter, inout Rng rng);
};

// Steps `march` along the ray through the first `count` volumes, each step read
// `phase` of its length along.
void march_view<M : IViewMarch>(inout M march, float3 pos, float3 dir, float phase, uint count, inout Jitter jitter, inout Rng rng)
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
                        march.step(pos + t * dir, extinction, dt, jitter, rng);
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
                    march.step(position, extinction, dt, jitter, rng);
            }
        }
    }
}

// `march_view` through the first `count` clouds as their spheres and billows
// (clouds/sphere_density.slang), with no volume read: the stretches of the ray that
// may hold cloud, each paced a majorant cell's length at a time as a walk paces its
// cells, under the cloud's whole extinction.
void march_spheres<M : IViewMarch>(inout M march, float3 pos, float3 dir, float phase, uint count, inout Jitter jitter, inout Rng rng)
{
    BenchVolume volume = BenchVolume(0);
    float voxel = finest_voxel(count);
    float step = MARCH_STEP_VOXELS * voxel;
    float step_max = bench.march.w * voxel;
    for (float2 span = clouds_span(pos, dir, 0.0, count); span.x < FLOAT_MAX && march.active(); span = clouds_span(pos, dir, span.y, count))
    {
        for (float start = span.x; start < span.y && march.active(); start += volume.cell_length)
        {
            uint step_count;
            float dt;
            march_steps(min(volume.cell_length, span.y - start), volume.extinction, step, step_max, march.depth(), bench.march.x, step_count, dt);
            for (uint i = 0; i < step_count && march.active(); i++)
            {
                float3 position = pos + (start + (float(i) + phase) * dt) * dir;
                float density = clouds_density(position, count);
                if (density > 0.0)
                    march.step(position, volume.extinction * density, dt, jitter, rng);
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
    float3 dir;
    bool sun_shines;
    float single_phase;
    // With a count, the sun's and the sky's light at every order, in place of the
    // sun's single scattering and the diffuse light.
    Octaves octaves;
    bool multiple_scattering;
    // Follows one scatter from the chosen step (`gathered_radiance`) instead of reading
    // the probes at every step.
    bool gather;
    // Reads the diffuse light once, at the chosen step, past the march, as Hu et al.
    // 2023 do: a network's read is costly, and one read a pixel is taken by all of a
    // warp's at once, where reads along the march the warp's pixels reach apart.
    bool reads_once;
    // The view's scatter splits into a forward peak, taken as straight on, and a broad
    // rest. Light the peak scatters keeps to the view, so with R the radiance arriving
    // along it, dR/dt = (1 - peak) sigma R - sigma (single scattering + (1 - peak) the
    // rest's in-scattering): the view attenuates at (1 - peak) sigma and scatters the
    // sun's beam by the whole phase, which keeps the peak's halo exact.
    bool forward_peak;
    float peak;
    float broad_g;
    float3 radiance;
    float transmittance;
    // The step chosen among those so far in proportion to the weight of the light it
    // scatters, where `gather` follows a scatter or `reads_once` reads.
    float3 chosen_position;
    // The weight of the diffuse light all steps so far scatter.
    float diffuse_weight;

    bool active()
    {
        return transmittance > bench.medium.z;
    }

    float depth()
    {
        return -log(transmittance);
    }

    [mutating]
    void step(float3 position, float extinction, float dt, inout Jitter jitter, inout Rng rng)
    {
        float step_depth = (1.0 - peak) * extinction * dt;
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
        if (multiple_scattering)
        {
            float diffuse_step = (1.0 - peak) * weight;
            diffuse_weight += diffuse_step;
            if (gather || reads_once)
            {
                if (rng.next4().x * diffuse_weight < diffuse_step)
                    chosen_position = position;
            }
            else
                radiance += diffuse_step * diffuse_radiance(position, dir, broad_g, jitter.next4().xyz);
        }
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
    Jitter jitter = Jitter(ray.s.pixel, bench.samples.y + frame.frame.w, ray.s.rng);
    float phase = jitter.next4().x;
    // The count is read at run time: compiled for a constant one the march runs
    // slower.
    uint count = bench.volume_count.x;
    ViewMarch march;
    march.count = count;
    march.light = Light();
    march.dir = dir;
    march.sun_shines = any(march.light.sun > 0.0);
    march.single_phase = cloud_phase(dot(dir, march.light.sun_direction), false);
    bool octaves = bench.options.y > 1 && (bench.options.z & CLOUD_BENCH_OCTAVES) != 0;
    march.octaves = Octaves(dir, march.light, march.single_phase, octaves);
    march.multiple_scattering = bench.options.y > 1 && !octaves;
    march.reads_once = (bench.options.z & CLOUD_BENCH_MRPNN) != 0;
    march.gather = !march.reads_once && (bench.options.z & CLOUD_BENCH_PROBE_GATHER) != 0;
    march.forward_peak = march.multiple_scattering && (bench.options.z & CLOUD_BENCH_FORWARD_PEAK) != 0;
    march.peak = march.forward_peak ? cloud_phase_peak(false) : 0.0;
    march.broad_g = march.forward_peak ? cloud_phase_broad_mean_cosine(false) : cloud_phase_mean_cosine(false);
    march.radiance = 0.0;
    march.transmittance = 1.0;
    march.chosen_position = 0.0;
    march.diffuse_weight = 0.0;
    march_view(march, pos, dir, phase, count, jitter, ray.s.rng);
    float3 radiance = march.radiance;
    if (march.diffuse_weight > 0.0)
    {
        if (march.reads_once)
            radiance += march.diffuse_weight * diffuse_radiance(march.chosen_position, dir, march.broad_g, jitter.next4().xyz);
        else if (march.gather)
            radiance += march.diffuse_weight * gathered_radiance(march.light, march.chosen_position, dir, march.forward_peak, count, ray.s.rng);
    }
    radiance += march.transmittance * march.light.sky_background(ray.s.pixel);
    float4 sum = bench.samples.y == 0 ? float4(0.0) : bench_approximation[ray.s.pixel];
    bench_approximation[ray.s.pixel] = sum + float4(radiance, 1.0 - march.transmittance);
}

// The sphere-graph light's march along the view (clouds/sphere_graph.slang). The sun's
// beam through the rescaled medium, whose extinction is `share` of the cloud's,
// scatters isotropically there and fades through it on its way to the view; the
// forward series fades through the whole extinction. The solve's fluence scatters and
// fades as that beam does; or, with CLOUD_BENCH_GRAPH_CLOSURE, it scatters by the
// droplets' phase, which the solve's flux gives a direction to, and fades through the
// whole extinction less the phase's forward peak, as `ViewMarch`'s diffuse light does.
struct GraphMarch : IViewMarch
{
    Light light;
    float3 dir;
    float3 across;
    float3 across2;
    // Of the cosine between the sun's light and the view's: `forward_single` and
    // `forward_angle`.
    float single_phase;
    float series_angle;
    float share;
    // The rescaled medium's extinction at unit density.
    float transport;
    bool closure;
    // `ViewMarch`'s, of the view's scatter of the fluence with `closure`.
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
    void step(float3 position, float extinction, float dt, inout Jitter jitter, inout Rng rng)
    {
        float step_depth = share * extinction * dt;
        float rescaled = share * extinction * transmittance * step_integral(step_depth) * dt / (4.0 * PI);
        float4 gradient[3];
        float4 fluence = graph_fluence(position, transport, gradient);
        if (any(light.sun > 0.0))
        {
            float2 depths;
            if ((bench.options.z & CLOUD_BENCH_GRAPH_SUN_MAP) != 0)
                depths = sun_depths(sun_depths_coordinate(position, light.sun_direction, across, across2));
            else
            {
                // To the volumes' ends both ways: the table reads either depth however
                // deep.
                float2 offsets = rng.next4().xy;
                uint level = uint(bench.march.z);
                uint count = bench.volume_count.x;
                if (graph.grid_cells.w != 0)
                {
                    float extinction = BenchVolume(0).extinction;
                    depths.x = clouds_optical_depth(position, light.sun_direction, extinction, finest_voxel(count), FLOAT_MAX, offsets.x, count);
                    depths.y = clouds_optical_depth(position, -light.sun_direction, extinction, finest_voxel(count), FLOAT_MAX, offsets.y, count);
                }
                else
                {
                    depths.x = optical_depth_volumes(position, light.sun_direction, FLOAT_MAX, 1.0, FLOAT_MAX, level, count, offsets.x);
                    depths.y = optical_depth_volumes(position, -light.sun_direction, FLOAT_MAX, 1.0, FLOAT_MAX, level, count, offsets.y);
                }
            }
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
    Jitter jitter = Jitter(ray.s.pixel, bench.samples.y + frame.frame.w, ray.s.rng);
    float phase = jitter.next4().x;
    GraphMarch march;
    march.light = Light();
    march.dir = ray.dir;
    sun_frame(march.light.sun_direction, march.across, march.across2);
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
    if (graph.grid_cells.w != 0)
        march_spheres(march, ray.pos, ray.dir, phase, bench.volume_count.x, jitter, ray.s.rng);
    else
        march_view(march, ray.pos, ray.dir, phase, bench.volume_count.x, jitter, ray.s.rng);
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
