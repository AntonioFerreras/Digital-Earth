"""Trains the stencil network for the sky's light (shaders/clouds/mrpnn.slang's
`bench_sky_network`) on features.py's rays and ground_truth.py --sky's transfers.

It reads the density's means about the point, on train.py's stencil, so that it reads
only what the sun's network reads beside the sun's depths. It is train.py's StencilNetwork
but for its outputs, in the stencil's frame and to order 2 (common.sh2_basis): per
spherical harmonic of the sky's radiance, the fluence and the flux of its light past
the first scatter, so that any sky's is the dot of its harmonics with them; and the
harmonics of the transmittance towards every direction, through which the sky's light
enters without scattering, which the view scatters into the sky's single scattering. The
shader turns the stencil about the sun as the sun's network does; here a uniformly
random rotation turns it, which leaves no direction special, and its light under a sky
is taken with the sky's harmonics in the turned frame, and its flux turned back.

The skies are drawn per ray, half of them the bench's own, from `earth bake-sky`, a sun
and a colour channel drawn from its table, which spaces its suns finest towards the
horizon, where the sky changes fastest; and half a mix, by a uniform weight, of a
uniform sky and max(0, cos)^POWERS about a direction drawn evenly over the sphere, a
hemisphere for power 0, which spans skies as lopsided as a low sun's and as even as an
overcast, so that the network holds under skies the bench's atmosphere never makes.
Every sky has a mean radiance of 1: the light is linear in the sky and the loss
relative, so a sunset's dimness would change nothing but the numbers' range.

The loss is each ray's symmetric relative error of its light, the diffuse light that modes/cloud_bench.slang's closure scatters towards the view at its
points, against the transfers' under the same sky, the light that enters without scattering
summed over features.py's marched directions for both, from the network's transmittance
and from the marched one; plus the transmittance's mean absolute error there. A ray's
light may near zero under a lobe that misses it, where a log would weigh the dark rays
most.

Run: pixi run -e py python python/clouds/sun_network/sky.py \\
         features_a.npz:sky_wdas.npz ... --hold features_d.npz:sky_wdas.npz \\
         --atmosphere atmosphere.f32 --out sky.json
"""

import argparse
import json
import math

import numpy as np
import torch

import common
import train

RAYS = 1024
POWERS = (0, 1, 4)
LEVELS = range(common.LEVEL_FIRST, common.LEVEL_LAST + 1)
HARMONICS = len(common.sh2_basis(0.0, 0.0, 1.0))
# The outputs: the fluence and the flux past the first scatter per harmonic, then the
# transmittance's harmonics.
OUTPUTS = 5 * HARMONICS


class Cloud:
    """A volume's density means per level at unit extinction, as features.py takes them."""

    def __init__(self, path, device):
        density, voxel, min_corner = common.load_cloud(path)
        nz, ny, nx = density.shape
        self.min_corner = torch.tensor(min_corner, dtype=torch.float32, device=device)
        self.box_size = torch.tensor([nx * voxel, ny * voxel, nz * voxel], dtype=torch.float32, device=device)
        # Level l's cells are 2^l of the file's voxels, half of common.load_cloud's, whose
        # density is at half the file's resolution.
        self.half_voxel = voxel / 2
        fine = torch.tensor(density.astype(np.float32), device=device)[None, None]
        self.means = []
        for level in LEVELS:
            factor = 2 ** (level - 1)
            pad = [(-n) % factor for n in (nx, ny, nz)]
            padded = torch.nn.functional.pad(fine, (0, pad[0], 0, pad[1], 0, pad[2]))
            self.means.append(torch.nn.functional.avg_pool3d(padded, factor))

    def read(self, offsets, k, centres):
        """Level k's means at `centres` (n, 3) plus `offsets` (n, s, 3): trilinear between
        the cells' centres, clamped to the outer ones, none outside the box."""
        mean = self.means[k]
        cell = self.half_voxel * 2.0 ** LEVELS[k]
        points = centres[:, None] + offsets
        q = points - self.min_corner
        size = torch.tensor(mean.shape[2:][::-1], dtype=torch.float32, device=points.device)
        grid = (q / (cell * size) * 2 - 1).reshape(1, -1, 1, 1, 3)
        value = torch.nn.functional.grid_sample(mean, grid, mode="bilinear", padding_mode="border", align_corners=False).reshape(points.shape[:-1])
        inside = ((q >= 0) & (q < self.box_size)).all(-1)
        return torch.where(inside, value, 0.0)


def load(case, clouds, device):
    """A features.py set and its cloud's ground_truth.py --sky transfers at its points."""
    set_path, truth_path = case.split(":")
    f = np.load(set_path)
    truth = np.load(truth_path)
    point = f["point"].reshape(-1, 3)
    shape = f["point"].shape[:2]
    cloud = str(f["cloud"])
    if cloud not in clouds:
        clouds[cloud] = Cloud(cloud, device)
    tensor = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)
    rays = shape[0]
    return {
        "cloud": clouds[cloud],
        "view": tensor(f["view"]),
        "point": tensor(f["point"]),
        "extinction": torch.full((rays,), float(f["extinction"]) * common.METRES_PER_UNIT, device=device),
        "sky_fluence": tensor(common.trilinear(truth["fluence"], point, float(truth["cell"]), truth["min_corner"]).reshape(*shape, HARMONICS)),
        "sky_flux": tensor(common.trilinear(truth["flux"], point, float(truth["cell"]), truth["min_corner"]).reshape(*shape, HARMONICS, 3)),
        "transmittance": tensor(f["transmittance"]),
    }


def batch(scenes, rays):
    """The scenes' rays `rays[i]` together, the scenes in the order given, with each
    cloud's span of them, so that the batch reads each cloud's means once."""
    out = {name: torch.cat([scene[name][r] for scene, r in zip(scenes, rays)]) for name in scenes[0] if name != "cloud"}
    spans, start = [], 0
    for scene, r in zip(scenes, rays):
        if spans and spans[-1][0] is scene["cloud"]:
            spans[-1][2] += len(r)
        else:
            spans.append([scene["cloud"], start, start + len(r)])
        start += len(r)
    out["spans"] = spans
    return out


def random_rotations(count, device):
    """Uniformly random rotations, by unit quaternions, their columns the turned frame's
    axes: (count, 3, 3)."""
    w, x, y, z = torch.nn.functional.normalize(torch.randn(count, 4, device=device), dim=1).unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], 1).reshape(count, 3, 3)


def stencil_reads(rays, offsets, rotation):
    """The stencil's reads about the rays' points, turned by `rotation` (n, 3, 3): per level
    each point's cell's optical depth, log(1 + mean extinction x cell): (n, levels, points)."""
    point = rays["point"].flatten(0, 1)
    points = rays["point"].shape[1]
    extinction = rays["extinction"].repeat_interleave(points)
    reads = []
    for k, level in enumerate(LEVELS):
        # The stencil's offsets in half voxels, which each cloud scales by its own.
        stencil = torch.einsum("nij,sj->nsi", rotation, offsets) * 2.0**level
        means = torch.cat([cloud.read(stencil[start * points : end * points] * cloud.half_voxel, k, point[start * points : end * points]) for cloud, start, end in rays["spans"]])
        cell = torch.cat([torch.full(((end - start) * points,), cloud.half_voxel * 2.0**level, device=point.device) for cloud, start, end in rays["spans"]])
        reads.append(torch.log1p(means * (extinction * cell)[:, None]))
    return torch.stack(reads, 1)


def zonal(power):
    """The order-2 zonal coefficients g_l of max(0, mu)^power, a step for power 0, scaled to
    a mean radiance of 1, so that about a direction u its harmonics are g_l Y_lm(u): per
    harmonic (HARMONICS,)."""
    mu = np.linspace(-1.0, 1.0, 400_001)
    profile = (mu > 0).astype(np.float64) if power == 0 else np.maximum(mu, 0.0) ** power
    legendre = [np.ones_like(mu), mu, 0.5 * (3 * mu * mu - 1)]
    g = [2 * math.pi * np.trapz(profile * p, mu) for p in legendre]
    return np.repeat(np.array(g) * 4 * math.pi / g[0], [1, 3, 5])


def harmonics(direction):
    """common.sh2_basis at directions (..., 3): (..., HARMONICS)."""
    return torch.stack(common.sh2_basis(*direction.unbind(-1)), -1)


def random_skies(count, zonals, device):
    """Per ray a sky's harmonics: a uniform sky mixed by a uniform weight with a zonal
    lobe about a direction drawn evenly over the sphere: (count, HARMONICS)."""
    direction = torch.nn.functional.normalize(torch.randn(count, 3, device=device), dim=1)
    uniform = torch.rand(count, device=device)
    g = zonals[torch.randint(0, len(zonals), (count,), device=device)] * (1 - uniform[:, None])
    c = g * harmonics(direction)
    return torch.cat([c[:, :1] + uniform[:, None] * math.sqrt(4 * math.pi), c[:, 1:]], 1)


def load_atmosphere(path, device):
    """`earth bake-sky`'s skies, each colour channel of each sun one, scaled to a mean
    radiance of 1: (3 suns, HARMONICS)."""
    rows = np.fromfile(path, "<f4").reshape(-1, 2 + 3 * HARMONICS)
    skies = torch.tensor(rows[:, 2 : 2 + 3 * HARMONICS].reshape(-1, HARMONICS, 3).transpose(0, 2, 1).reshape(-1, HARMONICS).copy(), device=device)
    return skies * math.sqrt(4 * math.pi) / skies[:, :1]


def draw_skies(count, zonals, atmosphere, share, device):
    """Per ray a sky's harmonics: with probability `share` one of the atmosphere's, else
    one of random_skies': (count, HARMONICS)."""
    picked = atmosphere[torch.randint(0, len(atmosphere), (count,), device=device)]
    return torch.where((torch.rand(count, device=device) < share)[:, None], picked, random_skies(count, zonals, device))


def evaluate(network, rays, offsets, sky, directions, unrotate, mean_cosine_scatter):
    """Per ray the log2 of its light under its `sky`, harmonics in the world, over the
    truth's, its symmetric relative error, and whether the truth is lit at all; and per
    point the transmittance's error at `directions`, features.py's, whose harmonics'
    pseudo-inverse is `unrotate`."""
    count, points = rays["point"].shape[:2]
    rotation = random_rotations(count * points, rays["view"].device)
    out = network(stencil_reads(rays, offsets, rotation))
    world = sky.repeat_interleave(points, 0)
    # Order 2 is closed under rotation: the sky in the turned frame is its fit, exact, to
    # its radiance at the directions, the world's at the directions turned.
    local = torch.einsum("id,nd->ni", unrotate, (harmonics(torch.einsum("nij,dj->ndi", rotation, directions)) * world[:, None]).sum(2))
    fluence = (local * out[:, :HARMONICS]).sum(1)
    flux = torch.einsum("nij,nj->ni", rotation, (local[..., None] * out[:, HARMONICS : 4 * HARMONICS].reshape(-1, HARMONICS, 3)).sum(1))
    true_fluence = (world * rays["sky_fluence"].flatten(0, 1)).sum(1)
    true_flux = (world[..., None] * rays["sky_flux"].flatten(0, 1)).sum(1)

    # The light that enters without scattering, from each direction against it.
    weight = 4 * math.pi / len(directions)
    radiance = world @ harmonics(directions).T
    transmittance = (harmonics(torch.einsum("nji,dj->ndi", rotation, directions)) * out[:, None, 4 * HARMONICS :]).sum(2)
    true_transmittance = rays["transmittance"].flatten(0, 1)
    fluence = fluence + weight * (radiance * transmittance).sum(1)
    flux = flux - weight * (radiance * transmittance) @ directions
    true_fluence = true_fluence + weight * (radiance * true_transmittance).sum(1)
    true_flux = true_flux - weight * (radiance * true_transmittance) @ directions

    towards = -rays["view"].repeat_interleave(points, 0)
    light = train.closure(fluence, flux, towards, mean_cosine_scatter).reshape(count, points).sum(1)
    truth = train.closure(true_fluence, true_flux, towards, mean_cosine_scatter).reshape(count, points).sum(1)
    lit = truth > 0
    tiny = torch.finfo(light.dtype).tiny
    log_error = torch.log2(light.clamp_min(tiny) / truth.clamp_min(tiny))
    relative = 2 * (light - truth).abs() / (light.abs() + truth).clamp_min(tiny)
    return log_error, relative, lit, transmittance - true_transmittance


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="+", help="SET.npz:SKY_TRUTH.npz")
    parser.add_argument("--hold", nargs="*", default=[], help="scenes scored but not trained on")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--transmittance-loss", type=float, default=1.0, help="its weight beside the rays'")
    parser.add_argument("--atmosphere", required=True, help="earth bake-sky's skies")
    parser.add_argument("--atmosphere-share", type=float, default=0.5, help="of the skies drawn in training")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    _, _, inverse = common.droplet_phase()
    mean_cosine_scatter = float(inverse.mean())
    clouds = {}
    data = {case: load(case, clouds, device) for case in args.scenes + args.hold}
    # Each cloud's scenes together, so that a batch reads each cloud's means once.
    train_scenes = sorted((data[case] for case in args.scenes), key=lambda scene: id(scene["cloud"]))
    sizes = torch.tensor([len(scene["view"]) for scene in train_scenes], device=device)
    offsets = torch.tensor(common.stencil_offsets(), device=device)
    zonals = torch.tensor(np.stack([zonal(p) for p in POWERS]), dtype=torch.float32, device=device)
    directions = torch.tensor(common.sphere_directions(common.TRANSMITTANCE_DIRECTIONS), dtype=torch.float32, device=device)
    unrotate = torch.linalg.pinv(harmonics(directions))
    atmosphere = load_atmosphere(args.atmosphere, device)
    network = train.StencilNetwork(args.width, len(offsets), OUTPUTS).to(device)
    optimizer = torch.optim.Adam(network.parameters(), 3e-3)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(0.75 * args.steps)], 1 / 3)
    for _ in range(args.steps):
        draws = (torch.rand(len(train_scenes), RAYS, device=device) * sizes[:, None]).long()
        rays = batch(train_scenes, draws)
        skies = draw_skies(len(rays["view"]), zonals, atmosphere, args.atmosphere_share, device)
        _, relative, lit, transmittance_error = evaluate(network, rays, offsets, skies, directions, unrotate, mean_cosine_scatter)
        # Every scene counts the same, as train.py's.
        loss = len(train_scenes) * (torch.where(lit, relative, 0.0).sum() / lit.sum().clamp_min(1) + args.transmittance_loss * transmittance_error.abs().mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    # The uniform hemisphere above the cloud, the bench's sky but for its colour.
    hemisphere = zonals[:1] * harmonics(torch.tensor([[0.0, 1.0, 0.0]], device=device))
    with torch.no_grad():
        for case, scene in data.items():
            scores = {"random skies": [], "hemisphere": [], "atmosphere": []}
            transmittance_errors = []
            for rays in torch.arange(len(scene["view"]), device=device).split(4 * RAYS):
                skies = {
                    "random skies": random_skies(len(rays), zonals, device),
                    "hemisphere": hemisphere.expand(len(rays), -1),
                    "atmosphere": draw_skies(len(rays), zonals, atmosphere, 1.0, device),
                }
                for name, sky in skies.items():
                    log_error, _, lit, transmittance_error = evaluate(network, batch([scene], [rays]), offsets, sky, directions, unrotate, mean_cosine_scatter)
                    scores[name].append(log_error[lit])
                transmittance_errors.append(transmittance_error)
            held = " (held out)" if case in args.hold else ""
            print(
                f"{case}{held}: "
                + ", ".join(f"{name} log2 error {torch.cat(e).abs().mean():.3f}, signed {torch.cat(e).mean():+.3f}" for name, e in scores.items())
                + f", transmittance rms {torch.cat(transmittance_errors).square().mean().sqrt():.3f}"
            )
    with open(args.out, "w") as f:
        json.dump({name: value.cpu().numpy().tolist() for name, value in network.state_dict().items()}, f)


if __name__ == "__main__":
    main()
