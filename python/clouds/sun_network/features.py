"""What the stencil network reads and what the view makes of it, along rays through
a ground truth (ground_truth.py): views of the cloud from directions all about it, of
the rays the bench counts as cloud, each ray's points drawn as the approximation's
march weighs its diffuse light, and at each point the network's reads, its frame
turned about the sun by a draw as the shader turns it: at each density level the
stencil's points' cells' optical depths and the sun's optical depth there, from the
sun's depths over that level's cells as modes/cloud_bench_mrpnn.slang's
`bake_sun_depths` marches them; with the sun's single scattering there and the ground
truth's fluence and flux,
so that train.py can score each ray's light as the bench scores a pixel; and each
point itself, with its transmittance towards common.sphere_directions, for networks
that read the density about it as they train.

Run: pixi run -e py python python/clouds/sun_network/features.py \\
         cache/clouds/wdas_cloud_half.ecld truth_a.npz --out features_a.npz
"""

import argparse
import math

import numpy as np
import taichi as ti

import common


def view_phase():
    """The view's phase, atmosphere/phase.slang's `cloud_phase` at 8 um without the
    reduced peak, by the cosine, and its forward peak's share, which the view's march
    takes as scattered straight on."""
    d = 8.0
    g_hg = math.exp(-0.0990567 / (d - 1.67154))
    g_draine = math.exp(-2.20679 / (d + 3.91029) - 0.428934)
    alpha = math.exp(3.62489 - 8.29288 / (d + 5.52825))
    w_draine = math.exp(-0.599085 / (d - 0.641583) - 0.665888)

    def phase(mu):
        hg = (1 - g_hg**2) / (4 * math.pi * (1 + g_hg**2 - 2 * g_hg * mu) ** 1.5)
        draine = (1 - g_draine**2) / (4 * math.pi) * (1 + alpha * mu * mu) / ((1 + alpha * (1 + 2 * g_draine**2) / 3) * (1 + g_draine**2 - 2 * g_draine * mu) ** 1.5)
        return (1 - w_draine) * hg + w_draine * draine

    return phase, 1 - w_draine


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cloud")
    parser.add_argument("truth")
    parser.add_argument("--rays", type=int, default=20_000)
    parser.add_argument("--points", type=int, default=4, help="per ray")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--extinction", type=float, default=common.EXTINCTION_PER_METRE, help="per metre at unit density, as the bench's")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    extinction = args.extinction * common.METRES_PER_UNIT

    ti.init(arch=ti.cuda, device_memory_GB=3.0)
    density_np, voxel, min_corner = common.load_cloud(args.cloud)
    truth = np.load(args.truth)
    sun = truth["sun"]
    nz, ny, nx = density_np.shape
    rng = np.random.default_rng(args.seed)
    phase, peak = view_phase()

    # The density's means over 2^level half-resolution voxels, a voxel here being two.
    levels = list(range(common.LEVEL_FIRST, common.LEVEL_LAST + 1))
    means = []
    for level in levels:
        factor = 2 ** (level - 1)
        size = [(n + factor - 1) // factor for n in (nz, ny, nx)]
        grid = np.zeros([s * factor for s in size], np.float32)
        grid[:nz, :ny, :nx] = density_np
        field = ti.field(ti.f32, shape=size)
        field.from_numpy(grid.reshape(size[0], factor, size[1], factor, size[2], factor).mean(axis=(1, 3, 5)) * extinction)
        means.append(field)
    del grid
    fine = ti.field(ti.f32, shape=(nz, ny, nx))
    fine.from_numpy(density_np.astype(np.float32) * extinction)

    box_min = ti.Vector(min_corner.tolist())
    box_size = ti.Vector([nx * voxel, ny * voxel, nz * voxel])
    sun_v = ti.Vector(sun.tolist())
    half_voxel = voxel / 2
    step = half_voxel
    centre = min_corner + 0.5 * np.array([nx, ny, nz]) * voxel
    radius = 0.5 * voxel * math.sqrt(nx * nx + ny * ny + nz * nz)

    @ti.func
    def box_range(pos, dir):
        inverse_dir = 1.0 / ti.select(ti.abs(dir) > 1e-12, dir, 1e-12)
        t0 = (box_min - pos) * inverse_dir
        t1 = (box_min + box_size - pos) * inverse_dir
        return ti.max(ti.min(t0, t1).max(), 0.0), ti.max(t0, t1).min()

    @ti.func
    def fine_extinction(pos):
        # Trilinear between the voxels' centres, none outside the grid.
        c = (pos - box_min) / voxel - 0.5
        low = ti.cast(ti.floor(c), ti.i32)
        f = c - low
        value = 0.0
        for dz, dy, dx in ti.static(ti.ndrange(2, 2, 2)):
            i = low + ti.Vector([dx, dy, dz])
            if i.x >= 0 and i.y >= 0 and i.z >= 0 and i.x < nx and i.y < ny and i.z < nz:
                w = (f.x if dx else 1 - f.x) * (f.y if dy else 1 - f.y) * (f.z if dz else 1 - f.z)
                value += w * fine[i.z, i.y, i.x]
        return value

    @ti.func
    def level_value(fields: ti.template(), pos, k: ti.template()):
        # Trilinear between the cells' centres, clamped to the outer ones, and none
        # outside the box, as the shader's `mean_extinction_volumes` reads them.
        value = 0.0
        q = pos - box_min
        if q.x >= 0 and q.y >= 0 and q.z >= 0 and q.x < box_size.x and q.y < box_size.y and q.z < box_size.z:
            field = ti.static(fields[k])
            last = ti.Vector([field.shape[2], field.shape[1], field.shape[0]]) - 1
            c = ti.min(ti.max(q / (half_voxel * 2 ** levels[k]) - 0.5, 0.0), ti.cast(last, ti.f32))
            low = ti.max(ti.min(ti.cast(ti.floor(c), ti.i32), last - 1), 0)
            f = c - low
            for dz, dy, dx in ti.static(ti.ndrange(2, 2, 2)):
                w = (f.x if dx else 1 - f.x) * (f.y if dy else 1 - f.y) * (f.z if dz else 1 - f.z)
                value += w * field[ti.min(low.z + dz, last.z), ti.min(low.y + dy, last.y), ti.min(low.x + dx, last.x)]
        return value

    # The sun's optical depth from each cell's centre of each level to the box's exit,
    # through that level's means a cell at a time.
    sun_depths = [ti.field(ti.f32, shape=field.shape) for field in means]

    @ti.kernel
    def bake_sun_depths(k: ti.template()):
        field = ti.static(sun_depths[k])
        cell = half_voxel * 2.0 ** levels[k]
        for z, y, x in field:
            pos = box_min + (ti.Vector([x, y, z]) + 0.5) * cell
            _, exit = box_range(pos, sun_v)
            depth = 0.0
            t = 0.0
            while t < exit:
                depth += level_value(means, pos + (t + 0.5 * cell) * sun_v, k) * cell
                t += cell
            field[z, y, x] = depth

    for k in range(len(levels)):
        bake_sun_depths(k)

    # Candidate rays: directions uniform over the sphere, through a disc across each
    # that covers the box, of which about a sixth meet the bench's coverage.
    candidates = 6 * args.rays
    view = rng.normal(size=(candidates, 3))
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    helper = np.where(np.abs(view[:, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
    across = np.cross(view, helper)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    across2 = np.cross(view, across)
    offset = radius * np.sqrt(rng.random(candidates))
    angle = 2 * math.pi * rng.random(candidates)
    origin = centre + (offset * np.cos(angle))[:, None] * across + (offset * np.sin(angle))[:, None] * across2 - (radius + 1.0) * view
    # Stratified shares of each ray's diffuse weight.
    shares = (np.arange(args.points)[None, :] + rng.random((candidates, args.points))) / args.points

    origins = ti.Vector.field(3, ti.f32, shape=candidates)
    origins.from_numpy(origin.astype(np.float32))
    views = ti.Vector.field(3, ti.f32, shape=candidates)
    views.from_numpy(view.astype(np.float32))
    share = ti.field(ti.f32, shape=(candidates, args.points))
    share.from_numpy(shares.astype(np.float32))
    opacity = ti.field(ti.f32, shape=candidates)
    points = ti.Vector.field(3, ti.f32, shape=(candidates, args.points))
    broad = 1.0 - peak

    @ti.kernel
    def march():
        for r in origins:
            pos, dir = origins[r], views[r]
            enter, exit = box_range(pos, dir)
            # The view's march attenuates at (1 - peak) times the extinction, so its
            # diffuse weight up to an optical depth tau is 1 - exp(-(1 - peak) tau): its
            # whole, which is the bench's coverage, then where it crosses each share.
            depth = 0.0
            t = enter
            while t < exit:
                depth += fine_extinction(pos + (t + 0.5 * step) * dir) * step
                t += step
            total = 1.0 - ti.exp(-broad * depth)
            opacity[r] = total
            depth = 0.0
            t = enter
            j = 0
            while t < exit and j < args.points:
                e = fine_extinction(pos + (t + 0.5 * step) * dir) * step
                before = (1.0 - ti.exp(-broad * depth)) / total
                after = (1.0 - ti.exp(-broad * (depth + e))) / total
                while j < args.points and share[r, j] <= after:
                    f = ti.min(ti.max((share[r, j] - before) / ti.max(after - before, 1e-12), 0.0), 1.0)
                    points[r, j] = pos + (t + f * step) * dir
                    j += 1
                depth += e
                t += step
            while j < args.points:
                points[r, j] = pos + exit * dir
                j += 1

    march()
    # The pixels the bench scores: the approximation's opacity above one half.
    kept = np.flatnonzero(opacity.to_numpy() > 0.5)[: args.rays]
    rays = len(kept)
    point = points.to_numpy()[kept].reshape(-1, 3)
    view = view[kept]

    positions = ti.Vector.field(3, ti.f32, shape=len(point))
    positions.from_numpy(point.astype(np.float32))
    sun_depth = ti.field(ti.f32, shape=len(point))
    sphere = ti.Vector.field(3, ti.f32, shape=common.TRANSMITTANCE_DIRECTIONS)
    sphere.from_numpy(common.sphere_directions(common.TRANSMITTANCE_DIRECTIONS).astype(np.float32))
    transmittance = ti.field(ti.f32, shape=(len(point), common.TRANSMITTANCE_DIRECTIONS))

    @ti.kernel
    def read():
        for c in positions:
            pos = positions[c]
            _, exit = box_range(pos, sun_v)
            depth = 0.0
            t = 0.0
            while t < exit:
                depth += fine_extinction(pos + (t + 0.5 * step) * sun_v) * step
                t += step
            sun_depth[c] = depth
        for c, j in transmittance:
            pos, dir = positions[c], sphere[j]
            _, exit = box_range(pos, dir)
            depth = 0.0
            t = 0.0
            while t < exit:
                depth += fine_extinction(pos + (t + 0.5 * step) * dir) * step
                t += step
            transmittance[c, j] = ti.exp(-depth)

    read()

    # The stencil network's reads, its frame turned about the sun by a draw per point.
    offsets = common.stencil_offsets()
    stencil_offsets = ti.Vector.field(3, ti.f32, shape=len(offsets))
    stencil_offsets.from_numpy(offsets)
    frame = common.stencil_frame(sun, rng.random(len(point))).astype(np.float32)
    frames = ti.Vector.field(3, ti.f32, shape=len(point))
    frames.from_numpy(frame)
    stencil = ti.field(ti.f32, shape=(len(point), len(levels), len(offsets), 2))

    @ti.kernel
    def read_stencil():
        for c, s in ti.ndrange(len(point), len(offsets)):
            x = frames[c]
            y = sun_v.cross(x)
            o = stencil_offsets[s]
            for k in ti.static(range(len(levels))):
                cell = half_voxel * 2.0 ** levels[k]
                p = positions[c] + cell * (o.x * x + o.y * y + o.z * sun_v)
                stencil[c, k, s, 0] = ti.log(1.0 + level_value(means, p, k) * cell)
                stencil[c, k, s, 1] = ti.log(1.0 + level_value(sun_depths, p, k))

    read_stencil()

    point_fluence = common.trilinear(truth["fluence"], point, float(truth["cell"]), min_corner)
    point_flux = common.trilinear(truth["flux"], point, float(truth["cell"]), min_corner)

    # The sun's single scattering per unit irradiance against the diffuse light's
    # weight W: sigma T p T_sun dt = p T_sun dW / (1 - peak).
    single = phase(np.repeat(view, args.points, axis=0) @ sun) * np.exp(-sun_depth.to_numpy()) / broad
    shape = (rays, args.points)
    np.savez(
        args.out,
        sun=sun,
        view=view,
        stencil=stencil.to_numpy().astype(np.float16).reshape(*shape, len(levels), len(offsets), 2),
        frame=frame.reshape(*shape, 3),
        single=single.reshape(shape),
        fluence=point_fluence.reshape(shape),
        flux=point_flux.reshape(*shape, 3),
        point=point.astype(np.float32).reshape(*shape, 3),
        transmittance=transmittance.to_numpy().astype(np.float16).reshape(*shape, -1),
        cloud=args.cloud,
        extinction=args.extinction,
    )
    print(f"{rays} rays of {candidates} -> {args.out}")


if __name__ == "__main__":
    main()
