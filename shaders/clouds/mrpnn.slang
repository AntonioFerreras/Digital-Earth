// MRPNN's stencil about a point of the clouds (Hu et al. 2023, "Deep Real-time Volumetric
// Rendering Using Multi-feature Fusion", as its released kernel reads it), for samples
// python/clouds/light_network/mrpnn.py fits a network of its form to. Its unit is a
// voxel of its volume: here one of the first cascade's bricks.

import clouds.bench_frame;
import clouds.brick_map;
import clouds.light_network;
import clouds.mrpnn_taps;
import common.constants;
import shared.bindings;
import shared.uniforms;

// Per tap, the density's mip and the sun's scaled transmittance.
public static const uint MRPNN_VALUES = 2 * MRPNN_TAPS;
// What the extinction a mip's transmittance is marched with falls by per mip (the
// kernel's 1 / 1.73).
static const float MRPNN_EXTINCTION_FALL = 1.0 / 1.73;
// The points along each axis of a mip's cell that the sun's depth is a mean over.
static const uint MRPNN_SUN_CELLS = 2;
// The scaled optical depth past which a walk to the sun stops: the beam is gone.
static const float MRPNN_DEPTH_MAX = 64.0;

public float mrpnn_voxel()
{
    return bricks.edge.x / float(BRICK_VOXELS);
}

// The middle of cell `cell` of the `cells` along each axis of the box `side` wide about
// `centre`.
float3 mrpnn_cell(float3 centre, float side, uint cell, uint cells)
{
    float3 place = float3(cell % cells, cell / cells % cells, cell / (cells * cells));
    return centre + ((place + 0.5) / float(cells) - 0.5) * side;
}

// The density's mip whose cells are `side` wide at `pos`, near cascade `near`: the mean
// over a box that wide, from the pyramid where a brick is no wider, else over the voxels
// of the cascade that holds `pos`.
float mrpnn_density(float3 pos, float side, uint near)
{
    uint cascade = cascade_of(pos, near);
    if (cascade >= bricks.size.y)
        return 0.0;
    float edge = brick_edge(cascade);
    if (side >= edge)
        return pyramid_reads_in(pos, side, cascade).x;
    uint cells = uint(round(side * float(BRICK_VOXELS) / edge));
    if (cells <= 1)
        return density_at(pos, cascade);
    float sum = 0.0;
    for (uint cell = 0; cell < cells * cells * cells; cell++)
        sum += density_at(mrpnn_cell(pos, side, cell, cells), cascade);
    return sum / float(cells * cells * cells);
}

// The sun's transmittance at `pos`, near cascade `near`, as the kernel's volume of mip
// `mip` holds it: through that mip of the density, which a mean of the depth over the
// mip's cell stands for, the extinction fallen once per mip.
float mrpnn_transmittance(float3 pos, uint mip, uint near)
{
    float side = mrpnn_voxel() * float(1u << mip);
    float fall = pow(MRPNN_EXTINCTION_FALL, float(mip));
    float extinction = bench.medium.x * bench.origin.w;
    uint cascade = min(cascade_of(pos, near), bricks.size.y - 1);
    float depth = 0.0;
    for (uint cell = 0; cell < MRPNN_SUN_CELLS * MRPNN_SUN_CELLS * MRPNN_SUN_CELLS; cell++)
        depth += brick_optical_depth(mrpnn_cell(pos, side, cell, MRPNN_SUN_CELLS), frame.sun_direction.xyz, cascade, extinction, FLOAT_MAX, MRPNN_DEPTH_MAX / fall, 0.5);
    return exp(-fall * depth / float(MRPNN_SUN_CELLS * MRPNN_SUN_CELLS * MRPNN_SUN_CELLS));
}

// The stencil about `pos`, a point of `cascade`, for a view along `view`, the unit
// `across` its frame's second axis: per tap the density at its mip, and the sun's
// transmittance through the mip the kernel reads it from, the tap's own but the second
// for the first's.
public void mrpnn_reads(float3 pos, float3 view, float3 across, uint cascade, out float reads[MRPNN_VALUES])
{
    float voxel = mrpnn_voxel();
    float3 third = cross(across, view);
    for (uint t = 0; t < MRPNN_TAPS; t++)
    {
        float4 tap = MRPNN_TAP[t];
        float3 offset = t < MRPNN_LOW_TAPS ? tap.x * view + tap.y * across + tap.z * third : tap.x * frame.sun_direction.xyz;
        float3 at = pos + voxel * offset;
        uint mip = uint(tap.w);
        reads[2 * t] = mrpnn_density(at, voxel * float(1u << mip), cascade);
        reads[2 * t + 1] = mrpnn_transmittance(at, max(mip, 1), cascade);
    }
}
