// A procedural cloud's voxels made on the GPU by src/render/CloudShape.zig, a kernel
// to each step of src/assets/ProceduralCloud.zig's `Noise.passes`: the spheres' union
// with its creases rounded, then per pass of the billows the distance to the surface
// the pass before left, the pass's noise about it, the noise's stretch and mean, and
// the surface moved by it.
//
// Lengths are in recipe units. The grid is cut into bricks, and a brick farther from
// every sphere's surface than the passes can move the cloud's holds no surface: its
// voxels are all inside or all outside, and every kernel writes them so without
// working on them.

import common.constants;

struct ShapeUniforms
{
    // xyz: voxels per axis; w: voxels per brick's edge.
    uint4 voxels;
    // xyz: bricks per axis; w: the spheres' count.
    uint4 bricks;
    // xyz: where voxel (0, 0, 0) starts; w: a voxel's edge.
    float4 origin;
    // x: the pass's displacement at most; y: its billows' size; z: how far from the
    // surface the pass reads its noise; w: how far from a sphere's surface the cloud's
    // may lie.
    float4 pass;
    // x: the pass's seed; y: the axis a line's kernel runs along; z: its taps either
    // side; w: whether the step is its chain's last.
    uint4 line;
    // x: the pass's place in `shape_calibration`; y: the noise's octaves; z: what an
    // octave's seed is past the one before's; w: the rounded cells' seed past the
    // pass's.
    uint4 noise_seeds;
    // The billows' noise: each octave's gain over the one before's, the folded
    // noise's gain, the rounded cells' share and their frequency in billows.
    float4 noise;
    // x: how far in from a cell's faces its feature point keeps; y: the squared
    // distance over which a cell's bump falls to nothing.
    float4 features;
    // xyz: the density's first texel in `shape_density`.
    uint4 density_first;
    // xyz: the cells per axis a step writes to `shape_cells`; w: their first slice there.
    uint4 cells;
    // xyz: the cells per axis it reads there, twice as fine; w: their first slice.
    uint4 finer;
    // x: what a density's level or the occupancy's distance is scaled by; y: the mean
    // density past which an occupancy texel holds cloud.
    float4 scale;
    // The Gaussian's taps, the centre's at `line.z`.
    float4 weights[8];
};

ConstantBuffer<ShapeUniforms> shape;
// xyz the centre and w the radius.
StructuredBuffer<float4> shape_spheres;
// Per brick BRICK_VALUES: its class with, above CLASS_BITS, how many spheres hold any
// of it, then those spheres while they fit.
RWStructuredBuffer<uint> shape_bricks;
// One inside the surface and zero outside.
[format("r8")]
RWTexture3D<float> shape_mask;
// What a step reads and what it writes, per voxel.
[format("r32f")]
RWTexture3D<float> shape_from;
[format("r32f")]
RWTexture3D<float> shape_to;
// The pass's noise, NOT_IN_BAND past its reach.
[format("r32f")]
RWTexture3D<float> shape_noise;
// The density as src/render/DensityAtlas.zig encodes it, from `shape.density_first` on.
[format("r8")]
RWTexture3D<float> shape_density;
// A volume's values per cell, each grid from a slice of its own on: the majorants, the
// density's levels or the occupancy.
[format("r16f")]
RWTexture3D<float> shape_cells;
// The pass's noise counted by value over its reach, HISTOGRAM_BINS, then over the
// surface's own voxels, as many again; then per group of GROUP_BINS bins the reach's
// count, the bits of the surface's stretched sum and the surface's count.
RWStructuredBuffer<uint> shape_histogram;
// Per pass: the noise's values that stretch to 0 and 1, and its mean over the surface
// after that.
RWStructuredBuffer<float4> shape_calibration;

static const uint BRICK_VALUES = 16;
static const uint CLASS_BITS = 2;
static const uint CLASS_OUTSIDE = 0;
static const uint CLASS_INSIDE = 1;
static const uint CLASS_ACTIVE = 2;
static const uint HISTOGRAM_BINS = 1 << 18;
static const uint HISTOGRAM_GROUPS = 1 << 9;
static const uint GROUP_BINS = HISTOGRAM_BINS / HISTOGRAM_GROUPS;
static const uint GROUP_COUNTS = 2 * HISTOGRAM_BINS;
static const uint GROUP_SUMS = GROUP_COUNTS + HISTOGRAM_GROUPS;
static const uint GROUP_SURFACE = GROUP_SUMS + HISTOGRAM_GROUPS;
static const float NOT_IN_BAND = -1.0;
static const float FLOAT_MIN = 1.175494351e-38;
// The squared distance, in voxels, of a voxel with none of the other side within a
// line's taps, and one more than the bits a side takes of a packed pair.
static const uint FAR = 4095;
static const uint PAIR_BITS = 12;
// src/render/DensityAtlas.zig's `steps`.
static const float DENSITY_STEPS = 255.0;

uint brick_head(uint3 voxel)
{
    uint3 brick = voxel / shape.voxels.w;
    return BRICK_VALUES * (brick.x + shape.bricks.x * (brick.y + shape.bricks.y * brick.z));
}

float3 centre(uint3 voxel)
{
    return shape.origin.xyz + (float3(voxel) + 0.5) * shape.origin.w;
}

uint3 along(uint axis)
{
    return uint3(axis == 0 ? 1 : 0, axis == 1 ? 1 : 0, axis == 2 ? 1 : 0);
}

// Whether the spheres hold any of each brick, and which may: a brick is inside where
// one sphere holds all of it deeper than the cloud's surface can come, outside where
// no sphere's surface comes that near, and active elsewhere.
[shader("compute")]
[numthreads(4, 4, 4)]
void classify(uint3 brick: SV_DispatchThreadID)
{
    if (any(brick >= shape.bricks.xyz))
        return;
    float edge = float(shape.voxels.w) * shape.origin.w;
    float3 middle = shape.origin.xyz + (float3(brick) + 0.5) * edge;
    float half_diagonal = 0.5 * sqrt(3.0) * edge;
    uint head = BRICK_VALUES * (brick.x + shape.bricks.x * (brick.y + shape.bricks.y * brick.z));
    bool inside = false;
    bool active = false;
    uint count = 0;
    for (uint index = 0; index < shape.bricks.w; index++)
    {
        float4 sphere = shape_spheres[index];
        float d = distance(middle, sphere.xyz) - sphere.w;
        inside = inside || d + half_diagonal < -shape.pass.w;
        active = active || abs(d) <= shape.pass.w + half_diagonal;
        if (d - half_diagonal < 0.0)
        {
            if (count < BRICK_VALUES - 1)
                shape_bricks[head + 1 + count] = index;
            count++;
        }
    }
    shape_bricks[head] = (inside ? CLASS_INSIDE : active ? CLASS_ACTIVE : CLASS_OUTSIDE) | count << CLASS_BITS;
}

// One where a voxel's centre lies in a sphere, zero elsewhere.
[shader("compute")]
[numthreads(4, 4, 4)]
void rasterize(uint3 voxel: SV_DispatchThreadID)
{
    if (any(voxel >= shape.voxels.xyz))
        return;
    uint head = brick_head(voxel);
    uint brick = shape_bricks[head];
    if ((brick & ((1u << CLASS_BITS) - 1)) != CLASS_ACTIVE)
    {
        shape_to[voxel] = (brick & ((1u << CLASS_BITS) - 1)) == CLASS_INSIDE ? 1.0 : 0.0;
        return;
    }
    float3 point = centre(voxel);
    uint count = brick >> CLASS_BITS;
    bool listed = count < BRICK_VALUES;
    bool inside = false;
    for (uint slot = 0; slot < (listed ? count : shape.bricks.w) && !inside; slot++)
    {
        float4 sphere = shape_spheres[listed ? shape_bricks[head + 1 + slot] : slot];
        float3 from_centre = point - sphere.xyz;
        inside = dot(from_centre, from_centre) < sphere.w * sphere.w;
    }
    shape_to[voxel] = inside ? 1.0 : 0.0;
}

// A line of the Gaussian that rounds the creases, zero past the grid's ends; the
// chain's last writes which side of a half the smoothed union is.
[shader("compute")]
[numthreads(4, 4, 4)]
void blur(uint3 voxel: SV_DispatchThreadID)
{
    if (any(voxel >= shape.voxels.xyz))
        return;
    uint axis = shape.line.y;
    int radius = int(shape.line.z);
    uint brick = shape_bricks[brick_head(voxel)] & ((1u << CLASS_BITS) - 1);
    float sum = brick == CLASS_INSIDE ? 1.0 : 0.0;
    if (brick == CLASS_ACTIVE)
    {
        int at = int(dot(voxel, along(axis)));
        int size = int(dot(shape.voxels.xyz, along(axis)));
        for (int tap = max(at - radius, 0); tap < min(at + radius + 1, size); tap++)
        {
            int k = tap - at + radius;
            sum += shape.weights[k / 4][k % 4] * shape_from[uint3(int3(voxel) + (tap - at) * int3(along(axis)))];
        }
    }
    if (shape.line.w != 0)
        shape_mask[voxel] = sum > 0.5 ? 1.0 : 0.0;
    else
        shape_to[voxel] = sum;
}

// A voxel's squared distances, in voxels, to the nearest inside the surface and to the
// nearest outside it, as one float.
float pair(uint to_inside, uint to_outside)
{
    return float(min(to_inside, FAR) | min(to_outside, FAR) << PAIR_BITS);
}

// The squared distance transform's first line, along x, from the mask: each side's
// nearest voxel within the line's taps.
[shader("compute")]
[numthreads(4, 4, 4)]
void distance_first(uint3 voxel: SV_DispatchThreadID)
{
    if (any(voxel >= shape.voxels.xyz))
        return;
    uint brick = shape_bricks[brick_head(voxel)] & ((1u << CLASS_BITS) - 1);
    if (brick != CLASS_ACTIVE)
    {
        shape_to[voxel] = brick == CLASS_INSIDE ? pair(0, FAR) : pair(FAR, 0);
        return;
    }
    bool inside = shape_mask[voxel] > 0.5;
    uint other = FAR;
    for (int step = 1; step <= int(shape.line.z) && other == FAR; step++)
    {
        int below = int(voxel.x) - step;
        int above = int(voxel.x) + step;
        bool met = below >= 0 && (shape_mask[uint3(below, voxel.yz)] > 0.5) != inside;
        met = met || (above < int(shape.voxels.x) && (shape_mask[uint3(above, voxel.yz)] > 0.5) != inside);
        if (met)
            other = uint(step * step);
    }
    shape_to[voxel] = inside ? pair(0, other) : pair(other, 0);
}

// A later line of it, along y or z: the least of each tap's squared offset and what the
// lines before found there (Felzenszwalb and Huttenlocher 2012's transform, a voxel's
// nearest being within the taps). The last writes the distance to the surface between
// the voxels' centres, negative inside.
[shader("compute")]
[numthreads(4, 4, 4)]
void distance_line(uint3 voxel: SV_DispatchThreadID)
{
    if (any(voxel >= shape.voxels.xyz))
        return;
    uint axis = shape.line.y;
    uint brick = shape_bricks[brick_head(voxel)] & ((1u << CLASS_BITS) - 1);
    uint2 least = brick == CLASS_INSIDE ? uint2(0, FAR) : uint2(FAR, 0);
    if (brick == CLASS_ACTIVE)
    {
        least = uint2(FAR, FAR);
        int at = int(dot(voxel, along(axis)));
        int size = int(dot(shape.voxels.xyz, along(axis)));
        int radius = int(shape.line.z);
        for (int tap = max(at - radius, 0); tap < min(at + radius + 1, size); tap++)
        {
            uint packed = uint(shape_from[uint3(int3(voxel) + (tap - at) * int3(along(axis)))]);
            uint offset = uint((tap - at) * (tap - at));
            least = min(least, offset + uint2(packed & FAR, packed >> PAIR_BITS));
        }
    }
    if (shape.line.w != 0)
        shape_to[voxel] = (sqrt(float(min(least.x, FAR))) - sqrt(float(min(least.y, FAR)))) * shape.origin.w;
    else
        shape_to[voxel] = pair(least.x, least.y);
}

// src/assets/ProceduralCloud.zig's `latticeHash`.
uint lattice_hash(int3 cell, uint seed)
{
    uint h = uint(cell.x) * 374761393u + uint(cell.y) * 668265263u + uint(cell.z) * 2246822519u + seed * 3266489917u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

static const float3 LATTICE_GRADIENTS[16] = {
    float3(1, 1, 0), float3(-1, 1, 0), float3(1, -1, 0), float3(-1, -1, 0),
    float3(1, 0, 1), float3(-1, 0, 1), float3(1, 0, -1), float3(-1, 0, -1),
    float3(0, 1, 1), float3(0, -1, 1), float3(0, 1, -1), float3(0, -1, -1),
    float3(1, 1, 0), float3(-1, 1, 0), float3(0, -1, 1), float3(0, -1, -1),
};

// Its `gradientNoise`, on a lattice that does not repeat.
float lattice_noise(float3 point, uint seed)
{
    float3 lowest = floor(point);
    int3 cell = int3(lowest);
    float3 within = point - lowest;
    float3 fade = within * within * within * (within * (within * 6.0 - 15.0) + 10.0);
    float sum = 0.0;
    for (uint corner = 0; corner < 8; corner++)
    {
        int3 up = int3(corner & 1, corner >> 1 & 1, corner >> 2 & 1);
        float3 weights = lerp(1.0 - fade, fade, float3(up));
        float3 gradient = LATTICE_GRADIENTS[lattice_hash(cell + up, seed) & 15];
        sum += weights.x * weights.y * weights.z * dot(gradient, within - float3(up));
    }
    return sum;
}

// Its `roundedCells`.
float rounded_cells(float3 point, uint seed)
{
    int3 cell = int3(floor(point));
    float nearest = FLOAT_MAX;
    for (int dz = -1; dz <= 1; dz++)
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int3 at = cell + int3(dx, dy, dz);
                float3 u = float3(lattice_hash(at, seed + 11), lattice_hash(at, seed + 29), lattice_hash(at, seed + 47)) / 4294967296.0;
                float3 feature = float3(at) + shape.features.x + (1.0 - 2.0 * shape.features.x) * u;
                float3 from_feature = point - feature;
                nearest = min(nearest, dot(from_feature, from_feature));
            }
    return sqrt(saturate(1.0 - nearest / shape.features.y));
}

// Its `billows`: the pass's noise at `point`.
float billows(float3 point)
{
    float sum = 0.0;
    float total = 0.0;
    float gain = 1.0;
    float frequency = 1.0 / shape.pass.y;
    for (uint octave = 0; octave < shape.noise_seeds.y; octave++)
    {
        sum += gain * min(1.0, abs(lattice_noise(point * frequency, shape.line.x + shape.noise_seeds.z * octave)) * shape.noise.y);
        total += gain;
        gain *= shape.noise.x;
        frequency *= 2.0;
    }
    float cells = rounded_cells(point * (shape.noise.w / shape.pass.y), shape.line.x + shape.noise_seeds.w);
    return lerp(sum / total, cells, shape.noise.z);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear_histogram(uint3 thread: SV_DispatchThreadID)
{
    if (thread.x < 2 * HISTOGRAM_BINS)
        shape_histogram[thread.x] = 0;
}

// The pass's noise for each voxel within its reach of the surface, read at the point of
// the surface nearest the voxel, and counted by value.
[shader("compute")]
[numthreads(4, 4, 4)]
void measure(uint3 voxel: SV_DispatchThreadID)
{
    if (any(voxel >= shape.voxels.xyz))
        return;
    float value = NOT_IN_BAND;
    float distance = (shape_bricks[brick_head(voxel)] & ((1u << CLASS_BITS) - 1)) == CLASS_ACTIVE ? shape_from[voxel] : FLOAT_MAX;
    if (abs(distance) < shape.pass.z + 1.5 * shape.origin.w)
    {
        // An active brick's band lies inside the grid, so every neighbour exists.
        float3 slope = float3(
            shape_from[voxel + uint3(1, 0, 0)] - shape_from[voxel - uint3(1, 0, 0)],
            shape_from[voxel + uint3(0, 1, 0)] - shape_from[voxel - uint3(0, 1, 0)],
            shape_from[voxel + uint3(0, 0, 1)] - shape_from[voxel - uint3(0, 0, 1)]);
        value = billows(centre(voxel) - distance / max(length(slope), FLOAT_MIN) * slope);
        uint bin = min(uint(value * float(HISTOGRAM_BINS)), HISTOGRAM_BINS - 1);
        InterlockedAdd(shape_histogram[bin], 1);
        if (abs(distance) < 1.5 * shape.origin.w)
            InterlockedAdd(shape_histogram[HISTOGRAM_BINS + bin], 1);
    }
    shape_to[voxel] = value;
}

// A group's share of the reach's histogram.
[shader("compute")]
[numthreads(64, 1, 1)]
void count_groups(uint3 thread: SV_DispatchThreadID)
{
    if (thread.x >= HISTOGRAM_GROUPS)
        return;
    uint count = 0;
    for (uint bin = thread.x * GROUP_BINS; bin < (thread.x + 1) * GROUP_BINS; bin++)
        count += shape_histogram[bin];
    shape_histogram[GROUP_COUNTS + thread.x] = count;
}

// The noise's 2nd and 98th percentiles over the pass's reach, between the two counted
// values either side as numpy's. A value is placed in its bin as if the bin's were
// evenly spread.
[shader("compute")]
[numthreads(1, 1, 1)]
void stretch()
{
    uint count = 0;
    for (uint group = 0; group < HISTOGRAM_GROUPS; group++)
        count += shape_histogram[GROUP_COUNTS + group];
    float2 at = float2(0.02, 0.98) * float(count - 1);
    uint4 ranks = uint4(uint(at.x), min(uint(at.x) + 1, count - 1), uint(at.y), min(uint(at.y) + 1, count - 1));
    float4 values = 0.0;
    uint before = 0;
    for (uint group = 0; group < HISTOGRAM_GROUPS; group++)
    {
        uint in_group = shape_histogram[GROUP_COUNTS + group];
        if (any(ranks >= before && ranks < before + in_group))
        {
            uint passed = before;
            for (uint bin = group * GROUP_BINS; bin < (group + 1) * GROUP_BINS; bin++)
            {
                uint held = shape_histogram[bin];
                bool4 here = ranks >= passed && ranks < passed + held;
                values = select(here, (float(bin) + (float4(ranks - passed) + 0.5) / float(max(held, 1))) / float(HISTOGRAM_BINS), values);
                passed += held;
            }
        }
        before += in_group;
    }
    float low = lerp(values.x, values.y, at.x - floor(at.x));
    float high = lerp(values.z, values.w, at.y - floor(at.y));
    shape_calibration[shape.noise_seeds.x] = float4(low, high, 0.0, float(count));
}

// A group's share of the surface's noise once the percentiles stretch to 0 and 1: its
// sum and its count.
[shader("compute")]
[numthreads(64, 1, 1)]
void sum_groups(uint3 thread: SV_DispatchThreadID)
{
    if (thread.x >= HISTOGRAM_GROUPS)
        return;
    float4 calibration = shape_calibration[shape.noise_seeds.x];
    float sum = 0.0;
    uint count = 0;
    for (uint bin = thread.x * GROUP_BINS; bin < (thread.x + 1) * GROUP_BINS; bin++)
    {
        uint held = shape_histogram[HISTOGRAM_BINS + bin];
        sum += float(held) * saturate(((float(bin) + 0.5) / float(HISTOGRAM_BINS) - calibration.x) / (calibration.y - calibration.x));
        count += held;
    }
    shape_histogram[GROUP_SUMS + thread.x] = asuint(sum);
    shape_histogram[GROUP_SURFACE + thread.x] = count;
}

// The stretched noise's mean over the surface.
[shader("compute")]
[numthreads(1, 1, 1)]
void mean()
{
    float sum = 0.0;
    uint count = 0;
    for (uint group = 0; group < HISTOGRAM_GROUPS; group++)
    {
        sum += asfloat(shape_histogram[GROUP_SUMS + group]);
        count += shape_histogram[GROUP_SURFACE + group];
    }
    float4 calibration = shape_calibration[shape.noise_seeds.x];
    calibration.z = sum / float(max(count, 1));
    shape_calibration[shape.noise_seeds.x] = calibration;
}

// Moves the surface by the pass's noise, as far in as out over it all: a pass before
// the last writes which side of it each voxel of its reach now lies, the last the
// density, the surface's cut through a voxel as its coverage.
[shader("compute")]
[numthreads(4, 4, 4)]
void displace(uint3 voxel: SV_DispatchThreadID)
{
    if (any(voxel >= shape.voxels.xyz))
        return;
    uint brick = shape_bricks[brick_head(voxel)] & ((1u << CLASS_BITS) - 1);
    if (brick != CLASS_ACTIVE)
    {
        if (shape.line.w != 0)
        {
            shape_density[shape.density_first.xyz + voxel] = brick == CLASS_INSIDE ? 1.0 : 0.0;
            shape_from[voxel] = brick == CLASS_INSIDE ? 1.0 : 0.0;
        }
        return;
    }
    float distance = shape_from[voxel];
    float value = shape_noise[voxel];
    float shift = 0.0;
    if (value != NOT_IN_BAND)
    {
        float4 calibration = shape_calibration[shape.noise_seeds.x];
        float normalized = saturate((value - calibration.x) / (calibration.y - calibration.x));
        shift = clamp(2.0 * shape.pass.x * (normalized - calibration.z), -shape.pass.x, shape.pass.x);
    }
    if (shape.line.w == 0)
    {
        if (value != NOT_IN_BAND)
            shape_mask[voxel] = distance - shift < 0.0 ? 1.0 : 0.0;
        return;
    }
    // The transform measures between centres either side of the surface, which lies
    // half a voxel nearer; a surface through a voxel's centre covers half.
    float to_surface = distance - (distance < 0.0 ? -0.5 : 0.5) * shape.origin.w - shift;
    // As the host's half float holds it.
    float density = f16tof32(f32tof16(saturate(0.5 - to_surface / shape.origin.w)));
    shape_density[shape.density_first.xyz + voxel] = density > 0.0 ? max(1.0, round(sqrt(density) * DENSITY_STEPS)) / DENSITY_STEPS : 0.0;
    // The distance has served; the steps after read the density itself here.
    shape_from[voxel] = density;
}

// The least half float at or above `value`.
float half_above(float value)
{
    uint half = f32tof16(value);
    return f16tof32(f16tof32(half) < value ? half + 1 : half);
}

// A cell's majorant: the most density in its voxels and those around them, which a
// trilinear read anywhere in it stays below, as the decoded density has it
// (src/render/DensityAtlas.zig's `decodedMajorant`, the cloud's largest density one).
[shader("compute")]
[numthreads(4, 4, 4)]
void majorants(uint3 cell: SV_DispatchThreadID)
{
    if (any(cell >= shape.cells.xyz))
        return;
    int3 first = max(int3(cell * shape.voxels.w) - 1, 0);
    int3 end = min(int3(cell * shape.voxels.w + shape.voxels.w) + 1, int3(shape.voxels.xyz));
    float most = 0.0;
    for (int z = first.z; z < end.z; z++)
        for (int y = first.y; y < end.y; y++)
            for (int x = first.x; x < end.x; x++)
                most = max(most, shape_from[uint3(x, y, z)]);
    float root = sqrt(most) + 1.0 / DENSITY_STEPS;
    shape_cells[cell + uint3(0, 0, shape.cells.w)] = most > 0.0 ? half_above(root * root) : 0.0;
}

// A walk level's majorants: each bounds the cells of the level before it covers.
[shader("compute")]
[numthreads(4, 4, 4)]
void coarser_majorants(uint3 cell: SV_DispatchThreadID)
{
    if (any(cell >= shape.cells.xyz))
        return;
    float most = 0.0;
    for (uint corner = 0; corner < 8; corner++)
    {
        uint3 fine = 2 * cell + uint3(corner & 1, corner >> 1 & 1, corner >> 2 & 1);
        if (all(fine < shape.finer.xyz))
            most = max(most, shape_cells[fine + uint3(0, 0, shape.finer.w)]);
    }
    shape_cells[cell + uint3(0, 0, shape.cells.w)] = most;
}

// The density's first level: its mean over a brick, air past the grid's end.
[shader("compute")]
[numthreads(4, 4, 4)]
void levels(uint3 cell: SV_DispatchThreadID)
{
    if (any(cell >= shape.cells.xyz))
        return;
    uint3 first = cell * shape.voxels.w;
    uint3 end = min(first + shape.voxels.w, shape.voxels.xyz);
    float sum = 0.0;
    for (uint z = first.z; z < end.z; z++)
        for (uint y = first.y; y < end.y; y++)
            for (uint x = first.x; x < end.x; x++)
                sum += shape_from[uint3(x, y, z)];
    shape_cells[cell + uint3(0, 0, shape.cells.w)] = sum * shape.scale.x;
}

// A level after it: the mean of the cells of the one before it covers.
[shader("compute")]
[numthreads(4, 4, 4)]
void coarser_levels(uint3 cell: SV_DispatchThreadID)
{
    if (any(cell >= shape.cells.xyz))
        return;
    float sum = 0.0;
    for (uint corner = 0; corner < 8; corner++)
    {
        uint3 fine = 2 * cell + uint3(corner & 1, corner >> 1 & 1, corner >> 2 & 1);
        if (all(fine < shape.finer.xyz))
            sum += shape_cells[fine + uint3(0, 0, shape.finer.w)];
    }
    shape_cells[cell + uint3(0, 0, shape.cells.w)] = sum * shape.scale.x;
}

// src/assets/ProceduralCloud.zig's `far`.
static const float NO_AIR = 1e20;

// Which of the occupancy's texels, of two voxels an axis, hold cloud: NO_AIR there and
// zero in air, the squared distances the transform starts from.
[shader("compute")]
[numthreads(4, 4, 4)]
void occupancy_seed(uint3 texel: SV_DispatchThreadID)
{
    if (any(texel >= shape.cells.xyz))
        return;
    float sum = 0.0;
    for (uint corner = 0; corner < 8; corner++)
    {
        uint3 voxel = 2 * texel + uint3(corner & 1, corner >> 1 & 1, corner >> 2 & 1);
        if (all(voxel < shape.voxels.xyz))
            sum += shape_from[voxel];
    }
    shape_to[texel] = sum / 8.0 > shape.scale.y ? NO_AIR : 0.0;
}

// A line of the squared distance transform from inside the cloud to its edge, over the
// whole line; the last writes the distance.
[shader("compute")]
[numthreads(4, 4, 4)]
void occupancy_line(uint3 texel: SV_DispatchThreadID)
{
    if (any(texel >= shape.cells.xyz))
        return;
    uint axis = shape.line.y;
    float least = shape_from[texel];
    if (least > 0.0)
    {
        int at = int(dot(texel, along(axis)));
        int size = int(dot(shape.cells.xyz, along(axis)));
        for (int tap = 0; tap < size; tap++)
            least = min(least, float((tap - at) * (tap - at)) + shape_from[uint3(int3(texel) + (tap - at) * int3(along(axis)))]);
    }
    if (shape.line.w != 0)
        shape_cells[texel + uint3(0, 0, shape.cells.w)] = sqrt(least) * shape.scale.x;
    else
        shape_to[texel] = least;
}
