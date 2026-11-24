"""Traces the sun's light through a bench volume: the fluence and flux of the light
past its first scatter, per unit of the sun's irradiance, on cells of CELL voxels; or
with --sky the sky's, per unit of each of its radiance's spherical harmonics to order 2
(common.sh2_basis), so that any sky's light past the first scatter is the dot of its
harmonics with these nine.

This is what MRPNN's networks (shaders/clouds/mrpnn.slang) learn to give from
the cloud about a point. Photons enter from a rectangle across the sun that covers the
box's shadow, each carrying the flux of its share of that rectangle; they scatter
by the droplets' phase past the first scatter, without absorption, until they leave
the box or reach the bounce limit, as the reference's paths do. Delta tracking
against each block's majorant skips empty blocks, and each tentative step adds its
length and its length times its direction to the cell at its midpoint, once the
photon has scattered: a track-length estimate of the fluence and the flux. The sky's
photons come from directions drawn evenly over the sphere, through a disc across each
that covers the box, each weighed by the harmonics of the direction it comes from.

Run: pixi run -e py python python/clouds/sun_network/ground_truth.py \\
         cache/clouds/wdas_cloud_half.ecld --sun 0.766 65 --out truth_a.npz
"""

import argparse
import math
import time

import numpy as np
import taichi as ti

import common

CELL = 2
# Voxels per block edge of the majorants.
BLOCK = 8
BATCH = 1 << 18
# Past a block's exit by this much, so that rounding never leaves a photon on its face.
EXIT_NUDGE = 2e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cloud")
    light = parser.add_mutually_exclusive_group(required=True)
    light.add_argument("--sun", type=float, nargs=2, metavar=("COS_ZENITH", "AZIMUTH_DEGREES"))
    light.add_argument("--sky", action="store_true")
    parser.add_argument("--photons", type=float, default=2**28)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extinction", type=float, default=common.EXTINCTION_PER_METRE, help="per metre at unit density, as the bench's")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    extinction = args.extinction * common.METRES_PER_UNIT

    # The sky's tally holds nine harmonics a cell.
    ti.init(arch=ti.cuda, device_memory_GB=5.0 if args.sky else 3.0, random_seed=args.seed)
    density_np, voxel, min_corner = common.load_cloud(args.cloud)
    nz, ny, nx = density_np.shape
    cz, cy, cx = (nz + CELL - 1) // CELL, (ny + CELL - 1) // CELL, (nx + CELL - 1) // CELL
    bz, by, bx = (nz + BLOCK - 1) // BLOCK, (ny + BLOCK - 1) // BLOCK, (nx + BLOCK - 1) // BLOCK
    sky = args.sky
    harmonics = len(common.sh2_basis(0.0, 0.0, 1.0)) if sky else 1
    photons = int(args.photons)

    density = ti.field(ti.f16, shape=(nz, ny, nx))
    density.from_numpy(density_np)
    padded = np.zeros((bz * BLOCK, by * BLOCK, bx * BLOCK), np.float16)
    padded[:nz, :ny, :nx] = density_np
    block_max = ti.field(ti.f32, shape=(bz, by, bx))
    block_max.from_numpy(padded.reshape(bz, BLOCK, by, BLOCK, bx, BLOCK).max(axis=(1, 3, 5)).astype(np.float32) * extinction)
    del padded
    tally = ti.Vector.field(4, ti.f32, shape=(cz, cy, cx, harmonics))
    g_hg, w_draine, inverse = common.droplet_phase()
    table = len(inverse) - 1
    draine_inverse = ti.field(ti.f32, shape=len(inverse))
    draine_inverse.from_numpy(inverse)

    box_min = ti.Vector(min_corner.tolist())
    box_size = ti.Vector([nx * voxel, ny * voxel, nz * voxel])
    corners = np.array([[min_corner[0] + i * nx * voxel, min_corner[1] + j * ny * voxel, min_corner[2] + k * nz * voxel] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    centre = corners.mean(axis=0)
    radius = np.linalg.norm(corners - centre, axis=1).max()
    centre_v = ti.Vector(centre.tolist())
    # The kernel takes every name either source uses, though it compiles only one.
    if sky:
        sun = across = across2 = np.zeros(3)
        rectangle = (0.0, 0.0, 0.0, 0.0)
        # Directions drawn at 1 / 4 pi, through the disc's area.
        area = 4 * math.pi * math.pi * radius * radius
    else:
        sun = common.sun_direction(*args.sun)
        across, across2 = common.sun_frame(sun)
        along1, along2 = (corners - centre) @ across, (corners - centre) @ across2
        rectangle = (along1.min(), along1.max(), along2.min(), along2.max())
        area = (rectangle[1] - rectangle[0]) * (rectangle[3] - rectangle[2])
    sun_v, across_v, across2_v = ti.Vector(sun.tolist()), ti.Vector(across.tolist()), ti.Vector(across2.tolist())

    @ti.func
    def frame(dir):
        """Frisvad's orthonormal basis about `dir`."""
        sign = 1.0 if dir.z >= 0 else -1.0
        a = -1.0 / (sign + dir.z)
        b = dir.x * dir.y * a
        return ti.Vector([1.0 + sign * dir.x * dir.x * a, sign * b, -sign * dir.x]), ti.Vector([b, sign + dir.y * dir.y * a, -dir.y])

    @ti.func
    def source_weights(source):
        """A photon's weight per tallied harmonic, as it comes from `source`."""
        if ti.static(sky):
            return ti.Vector(common.sh2_basis(source.x, source.y, source.z))
        else:
            return ti.Vector([1.0])

    @ti.func
    def scatter(dir):
        cos_theta = 0.0
        if ti.random() < w_draine:
            x = ti.random() * table
            i = ti.min(int(x), table - 1)
            cos_theta = ti.math.mix(draine_inverse[i], draine_inverse[i + 1], x - i)
        else:
            s = (1 - g_hg * g_hg) / (1 - g_hg + 2 * g_hg * ti.random())
            cos_theta = (1 + g_hg * g_hg - s * s) / (2 * g_hg)
        cos_theta = ti.math.clamp(cos_theta, -1.0, 1.0)
        sin_theta = ti.sqrt(ti.max(0.0, 1 - cos_theta * cos_theta))
        phi = 2 * math.pi * ti.random()
        t1, t2 = frame(dir)
        return (t1 * ti.cos(phi) * sin_theta + t2 * ti.sin(phi) * sin_theta + dir * cos_theta).normalized()

    @ti.kernel
    def trace(count: ti.i32, weight: ti.f32):
        for _ in range(count):
            source = sun_v
            pos = ti.Vector([0.0, 0.0, 0.0])
            if ti.static(sky):
                up = 2 * ti.random() - 1
                around = 2 * math.pi * ti.random()
                side = ti.sqrt(ti.max(0.0, 1 - up * up))
                source = ti.Vector([side * ti.cos(around), up, side * ti.sin(around)])
                e1, e2 = frame(source)
                r = radius * ti.sqrt(ti.random())
                angle = 2 * math.pi * ti.random()
                pos = centre_v + source * (radius + 1.0) + r * (ti.cos(angle) * e1 + ti.sin(angle) * e2)
            else:
                pos = centre_v + sun_v * (radius + 1.0) + across_v * ti.math.mix(rectangle[0], rectangle[1], ti.random()) + across2_v * ti.math.mix(rectangle[2], rectangle[3], ti.random())
            harmonic = source_weights(source)
            dir = -source
            inverse_dir = 1.0 / ti.select(ti.abs(dir) > 1e-12, dir, 1e-12)
            t0 = (box_min - pos) * inverse_dir
            t1 = (box_min + box_size - pos) * inverse_dir
            enter = ti.max(ti.min(t0, t1).max(), 0.0)
            alive = enter < ti.max(t0, t1).min()
            pos += dir * (enter + 1e-3)
            scatters = 0
            while alive:
                q = (pos - box_min) / voxel
                if q.x < 0 or q.y < 0 or q.z < 0 or q.x >= nx or q.y >= ny or q.z >= nz:
                    alive = False
                else:
                    block = ti.min(ti.cast(ti.floor(q / BLOCK), ti.i32), ti.Vector([bx - 1, by - 1, bz - 1]))
                    majorant = block_max[block.z, block.y, block.x]
                    low = block * BLOCK * voxel + box_min
                    inverse_dir = 1.0 / ti.select(ti.abs(dir) > 1e-12, dir, 1e-12)
                    exit = ti.max(ti.max((low - pos) * inverse_dir, (low + BLOCK * voxel - pos) * inverse_dir).min(), 0.0) + EXIT_NUDGE
                    t = exit
                    if majorant > 0:
                        t = ti.min(-ti.log(1.0 - ti.random()) / majorant, exit)
                    if scatters > 0 and majorant > 0:
                        cell = ti.cast(ti.floor((pos + dir * (0.5 * t) - box_min) / (voxel * CELL)), ti.i32)
                        if cell.x >= 0 and cell.y >= 0 and cell.z >= 0 and cell.x < cx and cell.y < cy and cell.z < cz:
                            for i in ti.static(range(harmonics)):
                                tally[cell.z, cell.y, cell.x, i] += weight * t * harmonic[i] * ti.Vector([1.0, dir.x, dir.y, dir.z])
                    pos += dir * t
                    if t < exit:
                        v = ti.cast(ti.floor((pos - box_min) / voxel), ti.i32)
                        if v.x >= 0 and v.y >= 0 and v.z >= 0 and v.x < nx and v.y < ny and v.z < nz:
                            if ti.random() * majorant < ti.cast(density[v.z, v.y, v.x], ti.f32) * extinction:
                                if scatters >= common.BOUNCE_LIMIT - 1:
                                    alive = False
                                else:
                                    scatters += 1
                                    dir = scatter(dir)

    start = time.time()
    weight = area / photons / (voxel * CELL) ** 3
    for done in range(0, photons, BATCH):
        trace(min(BATCH, photons - done), weight)
    ti.sync()
    values = tally.to_numpy()
    if not sky:
        values = values[..., 0, :]
    light = {} if sky else {"sun": sun}
    np.savez_compressed(args.out, fluence=values[..., 0], flux=values[..., 1:], cell=voxel * CELL, min_corner=min_corner, **light)
    print(f"{photons} photons in {time.time() - start:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
