// The cloud bench's light for the sun of `frame`, linear Rec.709: the air in the
// channels (clouds/air.slang), made of the spectral atmosphere; the sky's
// radiance by direction from the clouds' centre, marched through that air without the
// clouds, for the lighting; and the sun's irradiance through the air at the clouds'
// centre. Below the horizon the march ends at a black planet.

import atmosphere.media;
import atmosphere.scattering_luts;
import atmosphere.solar_disk;
import clouds.air;
import clouds.bench_frame;
import clouds.brick_map;
import clouds.cirrus;
import clouds.sky_probes;
import common.constants;
import common.spherical_harmonics;
import shared.bindings;
import shared.uniforms;
import spectral.cie;
import spectral.planck;

[format("rg16f")]
RWTexture3D<float2> sun_shadows_target;

static const float3 PROBE_LUMINANCE = float3(0.2126, 0.7152, 0.0722);

// Relative diffuse irradiance below the ice. Sample a cosine-weighted
// hemisphere at the surface, independent of the projected sun lattice.
// The paired march excludes cumulus here: its overhead term is applied
// at each receiver, as is the direct beam.
float ice_sky_gain(uint3 cell)
{
    float2 offset = float2(cell.xy) * float2(bricks.extent.xz) / float(ICE_SKY_SIDE - 1);
    float2 xz = bricks.corners[cell.z].xz + offset * brick_edge(cell.z);
    float3 up = normalize(bench.origin.xyz + float3(xz.x, 0, xz.y) * bench.origin.w);
    float3 world = up * (PLANET_RADIUS + 50.0);
    float3 east = normalize(cross(up, float3(0, 0, 1)));
    float3 north = cross(east, up);
    float2 energy = 0.0;
    float projected_cover = 0.0;
    const uint rays = 16;
    for (uint i = 0; i < rays; i++)
    {
        float r2 = (float(i) + 0.5) / float(rays);
        float phi = 2.39996323 * float(i);
        float3 dir = up * sqrt(1.0 - r2) + sqrt(r2) * (cos(phi) * east + sin(phi) * north);
        float2 span = air_span(world, dir);
        AirMarch march = AirMarch(world, dir, 0.5, false);
        float ice_t;
        float4 ice = cirrus_layer(march.air, world, dir, span, 0.5, ice_t, true);
        float3 clear, lit;
        march.march_shadow_pair(span.x, span.y, false, 0.0, ice_t, ice, clear, lit);
        energy += float2(dot(clear, PROBE_LUMINANCE), dot(lit, PROBE_LUMINANCE));
        projected_cover += ice.a;
    }
    // The air and surface approximations are driven by *total* incident
    // energy. Include direct irradiance in both estimates, otherwise a
    // bright scattering layer over a dark clear sky amplifies blue air
    // light even as it blocks the sun. Average over the footprint here;
    // the receiver samples the sharp beam independently.
    float3 sun = frame.sun_direction.xyz;
    float mu_s = dot(up, sun);
    float beam = dot(Air().sun * solar_ground(mu_s, false), PROBE_LUMINANCE);
    float cover = projected_cover / float(rays);
    energy *= PI / float(rays);
    energy += beam * float2(1.0, 1.0 - cover);
    // The unshadowed air march misses the change in diffuse light
    // below a deck as its altitude changes. Weight by measured cover
    // so clearing the ice also removes this correction.
    // Approximate interception on either leg of a scattered path.
    float intercepted = cover * (2.0 - cover);
    return probe_gain(energy) * lerp(1.0, twilight_air_column(mu_s), intercepted);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void trace_ice_sun(uint3 id: SV_DispatchThreadID)
{
    trace_ice_line(id.xy);
}

// Independent of cumulus occupancy, including lines that only hit air or ground.
[shader("compute")]
[numthreads(8, 8, 1)]
void bake_cirrus_shadows(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= bricks.lists.z / SHADOW_LINE_RAYS) || id.z >= bricks.size.y) return;
    // The square lattice encloses even a diagonal projection. Skip its
    // unused margins, including a border for the ground filter. Air beyond
    // the voxel volume can still sample the whole outermost projection.
    if (id.z + 1 < bricks.size.y)
    {
        float3 size = float3(bricks.extent.xyz);
        float2 extent = float2(dot(abs(bricks.sun_across[0].xyz), size),
                               dot(abs(bricks.sun_across[1].xyz), size));
        if (any(float2(id.xy) > extent + 4.0)) return;
    }
    float3 pos = sun_ray_point(id.z, float2(id.xy * SHADOW_LINE_RAYS));
    float3 line = bench.origin.xyz + pos * bench.origin.w;
    float beam = ice_transmission(line, frame.sun_direction.xyz);
    uint last = bricks.size.y - 1;
    float sky = 1.0;
    if ((id.z == last || id.z == (last > 1 ? last - 2 : 0)) && all(id.xy < ICE_SKY_SIDE))
        sky = ice_sky_gain(id);
    sun_shadows_target[uint3(id.xy, cirrus_slice(id.z))] = float2(beam, sky);
}

// The ray marcher's multiple-scattering table, as atmosphere/scattering_luts.slang
// lays it out.
Texture3D<float4> multiple_scattering_lut;
[format("rgba32f")]
RWTexture2D<float4> bench_air_target;
[format("rgba16f")]
RWTexture2D<float4> bench_sky_target;
// Texel (0, 0): the sun's irradiance; texels (1 + j, 0): the sky's radiance projected
// onto spherical harmonic j, for the approximation's sky light; texels
// (1 + SH3_COUNT + k, 0): the radiance of the sky's node k (`bake_sky_nodes`).
[format("rgba32f")]
RWTexture2D<float4> bench_sun_target;
[format("rg16f")]
RWTexture3D<float2> bench_sky_probes_target;
[format("rgba16f")]
RWTexture2DArray<float4> bench_sky_nodes_table_target;
RWStructuredBuffer<uint> bench_sky_nodes_scratch;

static const uint SKY_PROJECTION_DIRECTION_COUNT = 4096;

// The colour of `spectrum` lit by the sun, XYZ, summed over the bundles of the
// multiple-scattering table's slices, which stratify the CIE sampling from end to end.
interface ISunlitSpectrum
{
    Spectrum at(WavelengthBundle bundle, uint slice);
}

float3 sunlit_xyz<S : ISunlitSpectrum>(S spectrum)
{
    float3 xyz = 0.0;
    for (uint slice = 0; slice < MULTIPLE_SCATTERING_LUT_SIZE.z; slice++)
    {
        WavelengthBundle bundle = sample_wavelength_bundle(cie, multiple_scattering_slice_u(slice));
        Spectrum value = spectrum.at(bundle, slice);
        for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
            value[k] *= solar_irradiance(bundle.wavelength[k]);
        xyz += mul(bundle.xyz_weight, value);
    }
    return xyz / float(MULTIPLE_SCATTERING_LUT_SIZE.z);
}

// The sun's own light.
struct Sunlight : ISunlitSpectrum
{
    Spectrum at(WavelengthBundle bundle, uint slice)
    {
        return Spectrum(1.0);
    }
};

// One medium's extinction at unit density: Rayleigh, Mie or ozone.
struct Extinction : ISunlitSpectrum
{
    uint medium;

    Spectrum at(WavelengthBundle bundle, uint slice)
    {
        SpectralMediumBundle media = SpectralMediumBundle(ozone_cross_section, ozone_profile, bundle.wavelength, scene.media, asfloat(scene.config.w));
        Spectrum value;
        for (int k = 0; k < BUNDLE_WAVELENGTH_COUNT; k++)
            value[k] = media.extinction[k][medium];
        return value;
    }
};

// The multiple-scattering table's light at one of its texels.
struct Gathered : ISunlitSpectrum
{
    uint2 texel;

    Spectrum at(WavelengthBundle bundle, uint slice)
    {
        return multiple_scattering_lut.Load(int4(texel, slice, 0));
    }
};

// A thread to a texel of `bench_air`: each channel's value is the sunlit colour of
// what it holds over that of the sun's light alone.
[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void bake_air(uint3 thread: SV_DispatchThreadID)
{
    if (any(thread.xy >= BENCH_AIR_SIZE))
        return;
    float3 sunlight = xyz_to_rec709(sunlit_xyz(Sunlight()));
    float3 value = sunlight;
    if (thread.y < AIR_COEFFICIENTS_ROW)
        value = xyz_to_rec709(sunlit_xyz(Gathered(thread.xy))) / sunlight;
    else if (thread.x > AIR_SUN && thread.x <= AIR_OZONE)
        value = xyz_to_rec709(sunlit_xyz(Extinction(thread.x - AIR_RAYLEIGH))) / sunlight;
    else if (thread.x > AIR_OZONE)
        value = 0.0;
    // The spectral bake assumes a fixed grey ground. Cache the first
    // ground bounce per unit albedo in the spare channel, so the slider
    // can correct it without rebaking. A Lambertian lower hemisphere
    // contributes mu_s / (2 pi), reduced here for atmospheric losses.
    float2 uv = (float2(thread.xy) + 0.5) / float2(MULTIPLE_SCATTERING_LUT_SIZE.xy);
    float mu_s = multiple_scattering_mu_s_h(uv).x;
    float ground = 0.38 / PI * max(0.0, mu_s);
    bench_air_target[thread.xy] = float4(value, ground);
}

// The atmosphere is spherically symmetric, so every horizontal strip
// through the solar disk has one optical path. Integrate transmission
// (not optical depth) over the visible part, weighting by strip width.
[format("rgba16f")]
RWTexture2D<float4> bench_solar_target;

// Share one stratified set of wavelengths across the texels in a group.
groupshared float3 disk_extinction[64];
groupshared float3 disk_weight[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void bake_solar_disk(uint3 id: SV_DispatchThreadID, uint lane: SV_GroupIndex)
{
    WavelengthSample sample = sample_wavelength(cie, (float(lane) + 0.5) / 64.0);
    SpectralMedium medium = SpectralMedium(ozone_cross_section, ozone_profile, sample.wavelength, scene.media, asfloat(scene.config.w));
    disk_extinction[lane] = medium.extinction;
    disk_weight[lane] = xyz_to_rec709(sample.cmf * (sample.rcp_pdf * solar_irradiance(sample.wavelength)));
    GroupMemoryBarrierWithGroupSync();

    uint w, h;
    bench_solar_target.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;

    bool ground = id.y >= h - 2;
    float dip = ground ? 0.0 : MAX_DIP * float(id.y) / float(h - 3);
    float r = PLANET_RADIUS * rsqrt(1.0 - dip * dip);
    float u = float(id.x) / float(w - 1);
    float mu = lerp(-dip - SUN_ANGULAR_RADIUS, 1.0, u * u);

    SolarDisk disk = SolarDisk(mu, dip);
    Air air = Air();
    float3 white = 0.0;
    for (uint k = 0; k < 64; ++k)
        white += disk_weight[k];
    float3 sum = 0.0;
    float weights = 0.0;
    for (uint i = 0; i < SOLAR_STRIPS; i++)
    {
        float weight;
        float cosine = disk.strip(i, weight);
        float3 dir = float3(sqrt(max(0.0, 1.0 - cosine * cosine)), cosine, 0.0);
        ColumnDensity col = ColumnDensity(column_density_lut, float3(0.0, r, 0.0), dir);
        float3 beam = 0.0;
        for (uint k = 0; k < 64; ++k)
            beam += disk_weight[k] * exp(-dot(disk_extinction[k], col.density));
        beam /= white;
        if (id.y == h - 1)
            beam = 0.5 * (1.0 - exp(-air.scatter_depth(col.density)));
        sum += weight * beam * (ground ? max(cosine, 0.0) : 1.0);
        weights += weight;
    }
    bench_solar_target[id.xy] = float4(max(0.0, sum * (disk.visible_area / max(weights, 1e-8))), 0.0);
}

// The sky's radiance along `dir` from `pos`, planet-centred metres, without the clouds.
float3 sky_radiance_for_sun(float3 pos, float3 dir, float3 sun)
{
    float2 span = air_span(pos, dir);
    AirMarch march = AirMarch(pos, dir, sun, 0.5, false);
    AirMarch unused;
    march.march(span.x, span.y, span.y, unused, air_hits_ground(pos, dir));
    return march.light();
}

float3 sky_radiance(float3 pos, float3 dir)
{
    if (!cirrus_enabled()) return sky_radiance_for_sun(pos, dir, frame.sun_direction.xyz);
    // The global sky feeds the non-spatial paths. The altitude/sun table
    // stays clear: spatial probes account for the local cloud cover.
    float2 span = air_span(pos, dir);
    AirMarch march = AirMarch(pos, dir, 0.5, false);
    float ice_t;
    float4 ice = cirrus_layer(march.air, pos, dir, span, 0.5, ice_t);
    AirMarch unused;
    march.march(span.x, span.y, span.y, unused, air_hits_ground(pos, dir), 0.0, ice_t, ice);
    return march.light();
}

[shader("compute")]
[numthreads(MODE_GROUP_SIZE, MODE_GROUP_SIZE, 1)]
void bake_sky(uint3 thread: SV_DispatchThreadID)
{
    if (any(thread.xy >= BENCH_SKY_SIZE))
        return;
    float3 dir = sky_direction((float2(thread.xy) + 0.5) / float2(BENCH_SKY_SIZE));
    bench_sky_target[thread.xy] = float4(sky_radiance(bench.centre.xyz, dir), 0.0);
}

// The threads that share the projection's directions out, each taking every
// PROJECTION_THREADS-th: one thread looping over them all is slow however idle the GPU.
static const uint PROJECTION_THREADS = 64;
// Per thread and harmonic, the sky's radiance times the harmonic, summed over the
// thread's directions.
static groupshared float3 projection_sums[PROJECTION_THREADS * SH3_COUNT];

// One group, after `bake_sky`.
[shader("compute")]
[numthreads(PROJECTION_THREADS, 1, 1)]
void bake_sun(uint thread: SV_GroupIndex)
{
    // A Fibonacci sphere of directions, each reading its nearest texel.
    float3 sky[SH3_COUNT];
    for (uint j = 0; j < SH3_COUNT; j++)
        sky[j] = 0.0;
    for (uint i = thread; i < SKY_PROJECTION_DIRECTION_COUNT; i += PROJECTION_THREADS)
    {
        float z = 1.0 - (2.0 * float(i) + 1.0) / float(SKY_PROJECTION_DIRECTION_COUNT);
        float phi = float(i) * PI * (3.0 - sqrt(5.0));
        float ring = sqrt(1.0 - z * z);
        float3 dir = float3(ring * cos(phi), z, ring * sin(phi));
        uint2 texel = min(uint2(sky_uv(dir) * float2(BENCH_SKY_SIZE)), BENCH_SKY_SIZE - 1);
        float3 radiance = bench_sky_target[texel].rgb;
        float basis[SH3_COUNT] = sh_basis<3>(dir);
        for (uint j = 0; j < SH3_COUNT; j++)
            sky[j] += radiance * basis[j];
    }
    for (uint j = 0; j < SH3_COUNT; j++)
        projection_sums[SH3_COUNT * thread + j] = sky[j];
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        Air air = Air();
        bench_sun_target[uint2(0, 0)] = float4(air.sun_irradiance(bench.centre.xyz, frame.sun_direction.xyz), 0.0);
    }
    // A harmonic's sum is then a thread's.
    if (thread >= SH3_COUNT)
        return;
    float3 summed = 0.0;
    for (uint other = 0; other < PROJECTION_THREADS; other++)
        summed += projection_sums[SH3_COUNT * other + thread];
    bench_sun_target[uint2(1 + thread, 0)] = float4(4.0 * PI / float(SKY_PROJECTION_DIRECTION_COUNT) * summed, 0.0);
}

static const uint SKY_TEXEL_COUNT = BENCH_SKY_SIZE.x * BENCH_SKY_SIZE.y;
static const uint SKY_SCRATCH_SOLID = 2 * SKY_TEXEL_COUNT;
static const uint SKY_SCRATCH_WEIGHTS = 3 * SKY_TEXEL_COUNT;
static const uint SKY_SCRATCH_OVERLAPS = (3 + SKY_NODE_REACH) * SKY_TEXEL_COUNT;
static const uint SKY_SCRATCH_SUMS = SKY_SCRATCH_OVERLAPS + SKY_NODES * SKY_NODES;

// One thread per sky texel: evaluates `sky_node_weights` and solid angle once and caches
// the packed node indices, solid angle, and SKY_NODE_REACH weights in `bench_sky_nodes_scratch`.
[shader("compute")]
[numthreads(16, 16, 1)]
void eval_sky_texels(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= BENCH_SKY_SIZE))
        return;
    uint texel = id.y * BENCH_SKY_SIZE.x + id.x;
    float2 uv = (float2(id.xy) + 0.5) / float2(BENCH_SKY_SIZE);
    float3 dir = sky_direction(uv);
    SkyNodeWeights weights = sky_node_weights(dir, frame.sun_direction.xyz);
    // The texel's solid angle: cos(elevation) d(elevation) d(azimuth), its elevation
    // the square of 2 v - 1 times a quarter turn.
    float solid = sqrt(saturate(1.0 - dir.y * dir.y)) * 2.0 * PI * abs(2.0 * uv.y - 1.0) / float(BENCH_SKY_SIZE.y) * 2.0 * PI / float(BENCH_SKY_SIZE.x);
    uint packed0 = (weights.nodes[0] & 0xffu)
        | ((weights.nodes[1] & 0xffu) << 8)
        | ((weights.nodes[2] & 0xffu) << 16)
        | ((weights.nodes[3] & 0xffu) << 24);
    uint packed1 = (weights.nodes[4] & 0xffu)
        | ((weights.nodes[5] & 0xffu) << 8);
    bench_sky_nodes_scratch[2 * texel + 0] = packed0;
    bench_sky_nodes_scratch[2 * texel + 1] = packed1;
    bench_sky_nodes_scratch[SKY_SCRATCH_SOLID + texel] = asuint(solid);
    uint wbase = SKY_SCRATCH_WEIGHTS + SKY_NODE_REACH * texel;
    for (uint entry = 0; entry < SKY_NODE_REACH; entry++)
        bench_sky_nodes_scratch[wbase + entry] = asuint(weights.weights[entry]);
}

static const uint SKY_REDUCE_THREADS = 256;
static const uint SKY_REDUCE_BATCH = 16;
static groupshared float sky_reduce_buf[SKY_REDUCE_THREADS * SKY_REDUCE_BATCH];

// One workgroup per sky node (SKY_NODES groups of 256 threads): accumulates that node's
// row of the normal equations and RGB right-hand side with zero atomics and tree reduction.
[shader("compute")]
[numthreads(SKY_REDUCE_THREADS, 1, 1)]
void reduce_sky_nodes(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    uint node = group.x;
    if (node >= SKY_NODES)
        return;
    float row[SKY_NODES];
    for (uint k = 0; k < SKY_NODES; k++)
        row[k] = 0.0;
    float3 sum = 0.0;
    for (uint texel = lane; texel < SKY_TEXEL_COUNT; texel += SKY_REDUCE_THREADS)
    {
        uint packed0 = bench_sky_nodes_scratch[2 * texel + 0];
        uint packed1 = bench_sky_nodes_scratch[2 * texel + 1];
        uint n[SKY_NODE_REACH];
        n[0] = packed0 & 0xffu;
        n[1] = (packed0 >> 8) & 0xffu;
        n[2] = (packed0 >> 16) & 0xffu;
        n[3] = packed0 >> 24;
        n[4] = packed1 & 0xffu;
        n[5] = (packed1 >> 8) & 0xffu;
        if (n[0] != node && n[1] != node && n[2] != node && n[3] != node && n[4] != node && n[5] != node)
            continue;
        uint wbase = SKY_SCRATCH_WEIGHTS + SKY_NODE_REACH * texel;
        float w[SKY_NODE_REACH];
        float own = 0.0;
        for (uint entry = 0; entry < SKY_NODE_REACH; entry++)
        {
            w[entry] = asfloat(bench_sky_nodes_scratch[wbase + entry]);
            own += n[entry] == node ? w[entry] : 0.0;
        }
        if (own == 0.0)
            continue;
        float s_own = asfloat(bench_sky_nodes_scratch[SKY_SCRATCH_SOLID + texel]) * own;
        uint2 at = uint2(texel % BENCH_SKY_SIZE.x, texel / BENCH_SKY_SIZE.x);
        sum += s_own * bench_sky_target[at].rgb;
        for (uint entry = 0; entry < SKY_NODE_REACH; entry++)
            row[n[entry]] += s_own * w[entry];
    }

    // Reduce all SKY_NODES + 3 scalars across SKY_REDUCE_THREADS in 3 batches of <=16.
    for (uint batch = 0; batch < 3; batch++)
    {
        uint start = batch * SKY_REDUCE_BATCH;
        uint count = min(SKY_REDUCE_BATCH, SKY_NODES + 3 - start);
        for (uint j = 0; j < count; j++)
        {
            uint idx = start + j;
            float val = idx < SKY_NODES ? row[idx] : (idx == SKY_NODES ? sum.x : (idx == SKY_NODES + 1 ? sum.y : sum.z));
            sky_reduce_buf[lane * SKY_REDUCE_BATCH + j] = val;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = SKY_REDUCE_THREADS / 2; stride > 0; stride >>= 1)
        {
            if (lane < stride)
            {
                for (uint j = 0; j < count; j++)
                    sky_reduce_buf[lane * SKY_REDUCE_BATCH + j] += sky_reduce_buf[(lane + stride) * SKY_REDUCE_BATCH + j];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane < count)
        {
            uint idx = start + lane;
            float res = sky_reduce_buf[lane];
            if (idx < SKY_NODES)
                bench_sky_nodes_scratch[SKY_SCRATCH_OVERLAPS + node * SKY_NODES + idx] = asuint(res);
            else
                bench_sky_nodes_scratch[SKY_SCRATCH_SUMS + node * 3 + (idx - SKY_NODES)] = asuint(res);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

static groupshared float3 node_sums[SKY_NODES];
static groupshared float node_overlaps[SKY_NODES * SKY_NODES];

// One workgroup of SKY_NODES threads: non-negative least-squares solve via multiplicative
// updates (`min_{x >= 0} ||W x - L||^2`) so twilight horizon discontinuities never produce
// opposite-sign negative RGB oscillations across overlapping grid and sun-ring nodes.
[shader("compute")]
[numthreads(SKY_NODES, 1, 1)]
void solve_sky_nodes(uint thread: SV_GroupIndex)
{
    float row_sum = 0.0;
    for (uint c = 0; c < SKY_NODES; c++)
    {
        float v = asfloat(bench_sky_nodes_scratch[SKY_SCRATCH_OVERLAPS + SKY_NODES * thread + c]);
        node_overlaps[SKY_NODES * thread + c] = v;
        row_sum += v;
    }
    float3 b_i = max(float3(
        asfloat(bench_sky_nodes_scratch[SKY_SCRATCH_SUMS + 3 * thread + 0]),
        asfloat(bench_sky_nodes_scratch[SKY_SCRATCH_SUMS + 3 * thread + 1]),
        asfloat(bench_sky_nodes_scratch[SKY_SCRATCH_SUMS + 3 * thread + 2])), 0.0);
    float3 x_i = row_sum > 0.0 ? b_i / row_sum : float3(0.0);
    node_sums[thread] = x_i;
    GroupMemoryBarrierWithGroupSync();

    for (uint iter = 0; iter < 128; iter++)
    {
        float3 ax = 0.0;
        uint rb = SKY_NODES * thread;
        for (uint c = 0; c < SKY_NODES; c++)
            ax += node_overlaps[rb + c] * node_sums[c];
        x_i = x_i * (b_i / max(ax, float3(1e-20)));
        GroupMemoryBarrierWithGroupSync();
        node_sums[thread] = x_i;
        GroupMemoryBarrierWithGroupSync();
    }
    bench_sun_target[uint2(1 + SH3_COUNT + thread, 0)] = float4(x_i, 0.0);
}



// Per-probe scratch for `bake_sky_probes`: each ray's non-negative unshadowed and
// cloud-shadowed luminance marched at the probe's position, the 4 grid nodes and weights
// of each grid ray, and the resulting per-grid-node unshadowed luminances.
static groupshared float2 probe_ray_lum[SKY_PROBE_RAYS];
static groupshared uint4 probe_ray_nodes[SKY_PROBE_GRID_RAYS];
static groupshared float4 probe_ray_weights[SKY_PROBE_GRID_RAYS];
static groupshared float probe_grid_unshadowed[SKY_GRID_NODES];

// One 64-thread group per probe (group = (ix, cascade * SKY_PROBE_Y + iy, iz)):
// store the clear and local luminances of each node for the view network.
// Their ratio modulates the clear sky table without changing its chromaticity.
[shader("compute")]
[numthreads(SKY_PROBE_RAYS, 1, 1)]
void bake_sky_probes(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    uint cascade = group.y / SKY_PROBE_Y;
    uint iy = group.y % SKY_PROBE_Y;
    if (cascade >= bricks.size.y)
        return;
    uint3 cell = uint3(group.x, iy, group.z);
    float3 pos = sky_probe_bench_pos(cascade, cell);
    float edge = brick_edge(cascade);
    float spacing_xz = edge * float(bricks.extent.x) / float(SKY_PROBE_XZ - 1);
    float2 y_bounds = sky_probe_y_bounds(cascade);
    float spacing_y = (y_bounds.y - y_bounds.x) / float(SKY_PROBE_Y - 1);
    float box_size = max(spacing_xz, spacing_y);

    bool active = brick_seen(pos - 1.5 * box_size, 3.0 * box_size)
               && pyramid_reads_in(pos, 2.0 * box_size, cascade).x > 0.0;
    if (!active)
    {
        if (thread < SKY_NODES)
            bench_sky_probes_target[uint3(thread * SKY_PROBE_XZ + cell.x, group.y, cell.z)] = float2(0.0);
        return;
    }

    float3 world = bench.origin.xyz + pos * bench.origin.w;
    float r = length(world);
    if (r < PLANET_RADIUS + 50.0)
        world *= (PLANET_RADIUS + 50.0) / max(r, 1.0);

    SkyProbeFrame probe_frame = SkyProbeFrame(world, frame.sun_direction.xyz);
    float footprint_angle;
    float3 dir_local = sky_probe_ray(thread, probe_frame.sun_local, footprint_angle);
    float3 dir = probe_frame.to_world(dir_local);
    float2 span = air_span(world, dir);
    bool hits_ground = air_hits_ground(world, dir);
    AirMarch march = AirMarch(world, dir, 0.5, true);
    float3 unshadowed_rad;
    float3 shadowed_rad;
    float ice_t;
    float4 ice = cirrus_layer(march.air, world, dir, span, 0.5, ice_t, true);
    march.march_shadow_pair(span.x, span.y, hits_ground, hits_ground ? footprint_angle : 0.0,
                            ice_t, ice, unshadowed_rad, shadowed_rad);
    float u_lum = max(dot(max(unshadowed_rad, 0.0), PROBE_LUMINANCE), 0.0);
    float v_lum = max(dot(max(shadowed_rad, 0.0), PROBE_LUMINANCE), 0.0);
    probe_ray_lum[thread] = float2(u_lum, v_lum);

    if (thread < SKY_PROBE_GRID_RAYS)
    {
        SkyNodeWeights w = sky_node_weights(dir_local, probe_frame.sun_local);
        probe_ray_nodes[thread] = uint4(w.nodes[0], w.nodes[1], w.nodes[2], w.nodes[3]);
        probe_ray_weights[thread] = float4(w.weights[0], w.weights[1], w.weights[2], w.weights[3]);
    }
    GroupMemoryBarrierWithGroupSync();

    float2 node_uv = 0.0;
    if (thread < SKY_GRID_NODES)
    {
        float wsum = 0.0;
        for (uint ray = 0; ray < SKY_PROBE_GRID_RAYS; ray++)
        {
            uint4 n = probe_ray_nodes[ray];
            float4 w = probe_ray_weights[ray];
            float weight = (n.x == thread ? w.x : 0.0)
                         + (n.y == thread ? w.y : 0.0)
                         + (n.z == thread ? w.z : 0.0)
                         + (n.w == thread ? w.w : 0.0);
            node_uv += weight * probe_ray_lum[ray];
            wsum += weight;
        }
        if (wsum > 0.0)
            node_uv /= wsum;
        probe_grid_unshadowed[thread] = node_uv.x;
    }
    GroupMemoryBarrierWithGroupSync();

    if (thread < SKY_NODES)
    {
        if (thread >= SKY_GRID_NODES)
        {
            uint ring = thread - SKY_GRID_NODES;
            uint ray = SKY_PROBE_GRID_RAYS + ring;
            float3 ring_dir_local = sky_sun_ring_direction(ring, probe_frame.sun_local);
            SkyNodeWeights w = sky_node_weights(ring_dir_local, probe_frame.sun_local);
            float grid_u = w.weights[0] * probe_grid_unshadowed[w.nodes[0]]
                         + w.weights[1] * probe_grid_unshadowed[w.nodes[1]]
                         + w.weights[2] * probe_grid_unshadowed[w.nodes[2]]
                         + w.weights[3] * probe_grid_unshadowed[w.nodes[3]];
            float2 ray_uv = probe_ray_lum[ray];
            float ratio = probe_gain(ray_uv);
            float excess_u = max(ray_uv.x - grid_u, 0.0);
            node_uv = float2(excess_u, excess_u * ratio);
        }
        bench_sky_probes_target[uint3(thread * SKY_PROBE_XZ + cell.x, group.y, cell.z)] = node_uv;
    }
}

static const uint SKY_TABLE_RAYS_X = 128;
static const uint SKY_TABLE_RAYS_Y = 96;
static const uint SKY_TABLE_RAYS = SKY_TABLE_RAYS_X * SKY_TABLE_RAYS_Y;
static const uint SKY_TABLE_THREADS = 256;

static groupshared float3 tbl_rad[SKY_TABLE_THREADS];
static groupshared uint tbl_p0[SKY_TABLE_THREADS];
static groupshared uint tbl_p1[SKY_TABLE_THREADS];
static groupshared float tbl_solid[SKY_TABLE_THREADS];
static groupshared float tbl_w[SKY_TABLE_THREADS * SKY_NODE_REACH];

// One 256-thread group per (mu_s, altitude) table entry: marches clear-sky rays at that
// local sun elevation and altitude, accumulates the 42-node normal equations in shared
// memory, solves them, and stores the solved RGB radiances into `bench_sky_nodes_table_target`.
[shader("compute")]
[numthreads(SKY_TABLE_THREADS, 1, 1)]
void bake_sky_table(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    uint mu_idx = group.x;
    uint alt_idx = group.y;
    if (mu_idx >= SKY_TABLE_MU || alt_idx >= SKY_TABLE_ALT)
        return;

    float2 params = sky_table_params(mu_idx, alt_idx);
    float mu_s = params.x;
    float alt_m = max(params.y, 50.0);
    float3 pos = float3(0.0, PLANET_RADIUS + alt_m, 0.0);
    float3 sun = float3(sqrt(saturate(1.0 - mu_s * mu_s)), mu_s, 0.0);

    if (lane < SKY_NODES)
    {
        node_sums[lane] = 0.0;
        for (uint c = 0; c < SKY_NODES; c++)
            node_overlaps[SKY_NODES * lane + c] = 0.0;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint batch = 0; batch < SKY_TABLE_RAYS / SKY_TABLE_THREADS; batch++)
    {
        uint texel = batch * SKY_TABLE_THREADS + lane;
        uint tx = texel % SKY_TABLE_RAYS_X;
        uint ty = texel / SKY_TABLE_RAYS_X;
        float2 uv = (float2(tx, ty) + 0.5) / float2(SKY_TABLE_RAYS_X, SKY_TABLE_RAYS_Y);
        float3 dir = sky_direction(uv);
        float solid = sqrt(saturate(1.0 - dir.y * dir.y)) * 2.0 * PI * abs(2.0 * uv.y - 1.0) / float(SKY_TABLE_RAYS_Y) * 2.0 * PI / float(SKY_TABLE_RAYS_X);
        SkyNodeWeights w = sky_node_weights(dir, sun);
        tbl_rad[lane] = max(sky_radiance_for_sun(pos, dir, sun), 0.0);
        tbl_solid[lane] = solid;
        tbl_p0[lane] = (w.nodes[0] & 0xffu)
            | ((w.nodes[1] & 0xffu) << 8)
            | ((w.nodes[2] & 0xffu) << 16)
            | ((w.nodes[3] & 0xffu) << 24);
        tbl_p1[lane] = (w.nodes[4] & 0xffu)
            | ((w.nodes[5] & 0xffu) << 8);
        uint wb = lane * SKY_NODE_REACH;
        for (uint e = 0; e < SKY_NODE_REACH; e++)
            tbl_w[wb + e] = w.weights[e];
        GroupMemoryBarrierWithGroupSync();

        if (lane < SKY_NODES)
        {
            uint node = lane;
            uint row_base = SKY_NODES * node;
            for (uint k = 0; k < SKY_TABLE_THREADS; k++)
            {
                uint p0 = tbl_p0[k];
                uint p1 = tbl_p1[k];
                uint n0 = p0 & 0xffu;
                uint n1 = (p0 >> 8) & 0xffu;
                uint n2 = (p0 >> 16) & 0xffu;
                uint n3 = p0 >> 24;
                uint n4 = p1 & 0xffu;
                uint n5 = (p1 >> 8) & 0xffu;
                if (n0 != node && n1 != node && n2 != node && n3 != node && n4 != node && n5 != node)
                    continue;
                uint kw = k * SKY_NODE_REACH;
                float w0 = tbl_w[kw + 0];
                float w1 = tbl_w[kw + 1];
                float w2 = tbl_w[kw + 2];
                float w3 = tbl_w[kw + 3];
                float w4 = tbl_w[kw + 4];
                float w5 = tbl_w[kw + 5];
                float own = (n0 == node ? w0 : 0.0)
                          + (n1 == node ? w1 : 0.0)
                          + (n2 == node ? w2 : 0.0)
                          + (n3 == node ? w3 : 0.0)
                          + (n4 == node ? w4 : 0.0)
                          + (n5 == node ? w5 : 0.0);
                if (own == 0.0)
                    continue;
                float s_own = tbl_solid[k] * own;
                node_sums[node] += s_own * tbl_rad[k];
                node_overlaps[row_base + n0] += s_own * w0;
                node_overlaps[row_base + n1] += s_own * w1;
                node_overlaps[row_base + n2] += s_own * w2;
                node_overlaps[row_base + n3] += s_own * w3;
                node_overlaps[row_base + n4] += s_own * w4;
                node_overlaps[row_base + n5] += s_own * w5;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float3 b_i = 0.0;
    float3 x_i = 0.0;
    if (lane < SKY_NODES)
    {
        b_i = max(node_sums[lane], 0.0);
        float row_sum = 0.0;
        uint rb = SKY_NODES * lane;
        for (uint c = 0; c < SKY_NODES; c++)
            row_sum += node_overlaps[rb + c];
        x_i = row_sum > 0.0 ? b_i / row_sum : float3(0.0);
        node_sums[lane] = x_i;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint iter = 0; iter < 128; iter++)
    {
        if (lane < SKY_NODES)
        {
            float3 ax = 0.0;
            uint rb = SKY_NODES * lane;
            for (uint c = 0; c < SKY_NODES; c++)
                ax += node_overlaps[rb + c] * node_sums[c];
            x_i = x_i * (b_i / max(ax, float3(1e-20)));
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < SKY_NODES)
            node_sums[lane] = x_i;
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane < SKY_NODES)
        bench_sky_nodes_table_target[uint3(mu_idx, alt_idx, lane)] = float4(x_i, 0.0);
}
