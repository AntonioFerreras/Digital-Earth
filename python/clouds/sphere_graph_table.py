"""Fits the sphere-graph light's table of the sun's correction and writes it for the
bench to embed.

The diffusion solve (shaders/modes/cloud_bench_spheres.slang) misses what the droplets'
strongly forward phase does to the sun's fluence near lit surfaces. The table gives
what it misses over four dimensionless inputs, as the method's authors' does
(docs/research/20261121-sphere-graph-light.md): the transport depths towards the sun
and on past the point, the solve's value there, and its slope along the sun's light per
transport mean free path. This fits it to the bench's own phase and solve.

A set of clouds gives the samples: clusters of the procedural clouds' recipe, a third
of them bare, a third with their coarsest scale of billows as spheres and a third with
two, each under an extinction from the viewer's range and a sun of its own. For each,
photons traced on the GPU through the exact union of the spheres, scattering by the
droplets' phase as the reference's paths do, give the fluence on a grid;
sphere_graph_solve.py, the kernels' rebuild in NumPy, gives the solve's value and slope
at the grid's points inside the cloud. A sample's target is the fluence past the beam
the solve deposits from, less the solve's value.

The solve's value depends on what its spheres take from one another, the config's
`graph_exchange`, so each exchange has a table of its own, fitted to the same traces.

The table's nodes are then fitted directly: the table whose quadrilinear read, the
shader's, is nearest the targets in the least-squares sense, with a penalty on the
differences between neighbouring nodes that carries the samples' values flat into the
nodes none reaches. The penalty's weight is the one that serves clouds held out of the
fit best; a third set, seen by neither, gives the error printed.

The bench reads the table as a 3D texture whose z holds the value within slabs of the
slope, so this writes it slope-major as f16 (shaders/clouds/sphere_light.slang).

Run: pixi run -e py python python/clouds/sphere_graph_table.py \\
         src/render/sphere_graph_sun_table_through.f16 --exchange through
"""

import argparse
import math
import time
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import taichi as ti
import torch

import common
import sphere_graph_solve as graph

NODES = 24
# The inputs' squashes onto [0, 1] (clouds/sphere_light.slang's `sun_correction`).
DEPTH_SCALE = 3.0
VALUE_MAX = 2.5
SLOPE_SCALE = 0.6
# src/assets/ProceduralCloud.zig's: metres per recipe unit; the coarsest billows' size and
# each finer scale's share of it; and its `Grower`'s `attachment`.
METRES_PER_RECIPE_UNIT = 100.0
ELEMENT_SIZE = 1.3
SIZE_FALLOFF = 0.5
ATTACHMENT = 0.95
# The share of a plane that discs dropped at random, none on another, cover when no
# more fit (Feder 1980).
JAMMING_COVERAGE = 0.5471
# The billows' scales that are spheres, at most: a cloud of the set has none, one or two.
SPHERE_SCALES_MAX = 2
# src/viewer/Panel.zig's `bench_extinctions`, per metre: the least and the greatest.
EXTINCTION_RANGE = (0.05, 0.4)
# src/render/CloudBench.zig's `graph_cold_sweeps`: the unknowns as the frames leave them.
SWEEPS = 256
# The tally's cell, in recipe units: the authors'.
CELL = 0.1
# A cell whose centre the cloud holds lies within half its diagonal of the cloud, so
# photons skip empty space no nearer the cloud than this many cells, in steps no
# shorter than what keeps them past that half diagonal.
SKIP_BAND_CELLS = 1.5
SKIP_STEP_CELLS = 0.5
BATCH = 1 << 22
SURFACE_PROBES = 96


def exposed(centre: np.ndarray, radius: float, placed: np.ndarray, probes: np.ndarray) -> float:
    """The share of a sphere's surface outside the spheres already placed."""
    points = centre + radius * probes
    return 1.0 - (((points[:, None, :] - placed[None, :, :3]) ** 2).sum(-1) < placed[None, :, 3] ** 2).any(1).mean()


def grow(spheres: list, rng: np.random.Generator, count: int, radii: tuple, cos_min: float, exposed_min: float, parents=None, tries: int = 20000) -> None:
    """Attaches `count` spheres to the surfaces of `parents`, or of any, keeping those that stand out enough."""
    probes = graph.fibonacci(SURFACE_PROBES)
    while count > 0 and tries > 0:
        tries -= 1
        x, y, z, r = spheres[rng.choice(parents) if parents is not None else rng.integers(len(spheres))]
        cos_up = rng.uniform(cos_min, 1.0)
        sin_up = math.sqrt(1.0 - cos_up * cos_up)
        around = rng.uniform(0.0, 2.0 * math.pi)
        radius = rng.uniform(*radii)
        centre = np.array([x, y, z]) + ATTACHMENT * r * np.array([sin_up * math.cos(around), sin_up * math.sin(around), cos_up])
        if exposed(centre, radius, np.array(spheres), probes) > exposed_min:
            spheres.append((*centre, radius))
            count -= 1


def cover(spheres: list, rng: np.random.Generator, size: float) -> None:
    """A scale of the billows as spheres: puffs of `size` across over the surface the spheres leave open, at most half
    their parent across, as many as fit a width apart on average when placed at random."""
    apart = math.sqrt(4.0 * JAMMING_COVERAGE / math.pi)
    parents = np.array(spheres)
    puffs = []
    for index, (x, y, z, parent_radius) in enumerate(parents):
        radius = min(0.5 * size, 0.5 * parent_radius)
        if radius < 0.5 * SIZE_FALLOFF * size:
            continue
        directions = graph.fibonacci(math.ceil(16.0 * math.pi * parent_radius**2 / (2.0 * radius * apart) ** 2))
        others = np.delete(parents, index, 0)
        points = (x, y, z) + parent_radius * directions
        open_to_air = ~(((points[:, None, :] - others[None, :, :3]) ** 2).sum(-1) < others[None, :, 3] ** 2).any(1)
        puffs += [(*centre, radius) for centre in (x, y, z) + ATTACHMENT * parent_radius * directions[open_to_air]]
    placed = np.zeros((0, 4))
    for puff in np.array(puffs)[rng.permutation(len(puffs))]:
        if (((placed[:, :3] - puff[:3]) ** 2).sum(1) >= (apart * (placed[:, 3] + puff[3])) ** 2).all():
            placed = np.concatenate([placed, puff[None, :]])
    spheres += [tuple(puff) for puff in placed]


def cluster(seed: int, sphere_scales: int) -> np.ndarray:
    """A cloud of the procedural clouds' recipe (src/assets/ProceduralCloud.zig), in recipe units: two rows of large
    spheres with lobes, a tower, and small and tiny spheres over the surface, then the coarsest `sphere_scales` of the
    billows as spheres. Built with z up, as the authors'; (n, 4) with y up."""
    rng = np.random.default_rng(seed)
    spheres = []
    for row, y in enumerate((-0.9, 0.9)):
        x = -3.2 + 0.5 * row
        while x < 3.2:
            r = rng.uniform(0.9, 1.25)
            spheres.append((x, y + rng.uniform(-0.3, 0.3), 0.55 * r + rng.uniform(-0.1, 0.1), r))
            x += r * rng.uniform(1.05, 1.35)
    grow(spheres, rng, 10, (0.65, 0.95), 0.35, 0.35)
    tower = len(spheres)
    spheres += [(0.8, 0.2, 2.6, 0.85), (1.0, 0.1, 3.5, 0.7), (1.15, 0.25, 4.25, 0.55)]
    grow(spheres, rng, 6, (0.3, 0.5), 0.0, 0.4, parents=range(tower, len(spheres)))
    grow(spheres, rng, 34, (0.3, 0.5), -0.25, 0.4)
    grow(spheres, rng, 60, (0.13, 0.24), -0.3, 0.45)
    for scale in range(sphere_scales):
        cover(spheres, rng, ELEMENT_SIZE * SIZE_FALLOFF**scale)
    return np.array(spheres)[:, [0, 2, 1, 3]]


def cloud_set(first_seed: int, count: int) -> list[dict]:
    """`count` clouds, each a cluster, a transport extinction per recipe unit drawn evenly in its logarithm over the
    viewer's range, and a direction towards a sun drawn evenly over the sky."""
    share = 1.0 - common.droplet_mean_cosine()
    clouds = []
    for seed in range(first_seed, first_seed + count):
        # A stream apart from the cluster's.
        rng = np.random.default_rng([seed, 1])
        extinction = math.exp(rng.uniform(*np.log(EXTINCTION_RANGE)))
        sun = common.sun_direction(rng.uniform(0.0, 1.0), rng.uniform(0.0, 360.0))
        clouds.append(dict(seed=seed, spheres=cluster(seed, seed % (SPHERE_SCALES_MAX + 1)), transport=share * extinction * METRES_PER_RECIPE_UNIT, sun=sun))
    return clouds


@ti.func
def frame(dir):
    """Frisvad's orthonormal basis about `dir`."""
    sign = 1.0 if dir.z >= 0 else -1.0
    a = -1.0 / (sign + dir.z)
    b = dir.x * dir.y * a
    return ti.Vector([1.0 + sign * dir.x * dir.x * a, sign * b, -sign * dir.x]), ti.Vector([b, sign + dir.y * dir.y * a, -dir.y])


@ti.kernel
def trace(spheres: ti.types.ndarray(dtype=ti.math.vec4, ndim=1), draine_inverse: ti.types.ndarray(dtype=ti.f32, ndim=1),
          tally: ti.types.ndarray(dtype=ti.f32, ndim=3), g_hg: ti.f32, w_draine: ti.f32, origin: ti.math.vec3, centre: ti.math.vec3,
          radius: ti.f32, sun: ti.math.vec3, across: ti.math.vec3, across2: ti.math.vec3, rectangle: ti.math.vec4, extinction: ti.f32,
          count: ti.i32):
    """Follows `count` photons from the rectangle across the sun through the union of `spheres`, of `extinction` inside:
    by delta tracking against that extinction near the cloud, each tentative collision counted in `tally`'s cell, which
    estimates the fluence there, inside the cloud or not."""
    table = draine_inverse.shape[0] - 1
    band = SKIP_BAND_CELLS * CELL
    for _ in range(count):
        pos = centre + sun * radius + across * ti.math.mix(rectangle[0], rectangle[1], ti.random()) + across2 * ti.math.mix(rectangle[2], rectangle[3], ti.random())
        dir = -sun
        scatters = 0
        alive = True
        while alive:
            gap = 1e30
            for i in range(spheres.shape[0]):
                gap = ti.min(gap, (pos - spheres[i].xyz).norm() - spheres[i].w)
            if gap > band:
                away = pos - centre
                if away.dot(dir) > 0 and away.norm() > radius:
                    alive = False
                else:
                    pos += dir * ti.max(gap - band, SKIP_STEP_CELLS * CELL)
            else:
                pos += dir * (-ti.log(1.0 - ti.random()) / extinction)
                cell = ti.cast(ti.floor((pos - origin) / CELL), ti.i32)
                if cell.x >= 0 and cell.y >= 0 and cell.z >= 0 and cell.x < tally.shape[2] and cell.y < tally.shape[1] and cell.z < tally.shape[0]:
                    tally[cell.z, cell.y, cell.x] += 1.0
                inside = False
                for i in range(spheres.shape[0]):
                    if (pos - spheres[i].xyz).norm_sqr() < spheres[i].w * spheres[i].w:
                        inside = True
                if inside:
                    scatters += 1
                    if scatters >= common.BOUNCE_LIMIT:
                        alive = False
                    else:
                        cos_theta = 0.0
                        if ti.random() < w_draine:
                            x = ti.random() * table
                            slot = ti.min(int(x), table - 1)
                            cos_theta = ti.math.mix(draine_inverse[slot], draine_inverse[slot + 1], x - slot)
                        else:
                            s = (1 - g_hg * g_hg) / (1 - g_hg + 2 * g_hg * ti.random())
                            cos_theta = (1 + g_hg * g_hg - s * s) / (2 * g_hg)
                        cos_theta = ti.math.clamp(cos_theta, -1.0, 1.0)
                        sin_theta = ti.sqrt(ti.max(0.0, 1 - cos_theta * cos_theta))
                        phi = 2 * math.pi * ti.random()
                        t1, t2 = frame(dir)
                        dir = (t1 * ti.cos(phi) * sin_theta + t2 * ti.sin(phi) * sin_theta + dir * cos_theta).normalized()


def trace_fluence(cloud: dict, tally_count: float) -> dict:
    """`cloud` with the fluence per unit of the sun's irradiance at the tally's cells whose centres it holds, and those
    centres: from as many photons as count `tally_count` times in a cell of unit fluence."""
    spheres, sun = cloud["spheres"], cloud["sun"]
    extinction = cloud["transport"] / (1.0 - common.droplet_mean_cosine())
    low = (spheres[:, :3] - spheres[:, 3:]).min(0) - SKIP_BAND_CELLS * CELL
    cells = np.ceil(((spheres[:, :3] + spheres[:, 3:]).max(0) + SKIP_BAND_CELLS * CELL - low) / CELL).astype(int)
    centre = low + 0.5 * cells * CELL
    radius = 0.5 * np.linalg.norm(cells * CELL)
    across, across2 = common.sun_frame(sun)
    along = [(spheres[:, :3] - centre) @ axis for axis in (across, across2)]
    rectangle = [bound for a in along for bound in ((a - spheres[:, 3]).min() - CELL, (a + spheres[:, 3]).max() + CELL)]
    area = (rectangle[1] - rectangle[0]) * (rectangle[3] - rectangle[2])
    photons = int(tally_count * area / (extinction * CELL**3))

    g_hg, w_draine, inverse = common.droplet_phase()
    tally = ti.ndarray(ti.f32, shape=tuple(int(n) for n in cells[::-1]))
    tally.fill(0.0)
    spheres_gpu = ti.ndarray(ti.math.vec4, shape=len(spheres))
    spheres_gpu.from_numpy(spheres.astype(np.float32))
    inverse_gpu = ti.ndarray(ti.f32, shape=len(inverse))
    inverse_gpu.from_numpy(inverse)
    vector = lambda values: ti.Vector([float(v) for v in values])
    for done in range(0, photons, BATCH):
        trace(spheres_gpu, inverse_gpu, tally, g_hg, w_draine, vector(low), vector(centre), radius, vector(sun), vector(across), vector(across2),
              vector(rectangle), extinction, min(BATCH, photons - done))
    ti.sync()
    fluence = tally.to_numpy() * area / (photons * extinction * CELL**3)

    k, j, i = np.meshgrid(*(np.arange(n) for n in cells[::-1]), indexing="ij")
    points = low + (np.stack([i, j, k], -1).reshape(-1, 3) + 0.5) * CELL
    held = np.zeros(len(points), bool)
    for x, y, z, r in spheres:
        held |= ((points - (x, y, z)) ** 2).sum(1) < r * r
    return dict(cloud, points=points[held], fluence=fluence.reshape(-1)[held], photons=photons)


def chords(points: np.ndarray, spheres: np.ndarray, direction: np.ndarray, chunk: int = 20000) -> np.ndarray:
    return np.concatenate([graph.union_chord(points[start : start + chunk], spheres, direction) for start in range(0, len(points), chunk)])


def samples(through: bool, cloud: dict) -> dict:
    """A traced cloud's samples: the table's four inputs at its points, and the fluence the solve's value should give
    with the correction, the whole less the beam through the rescaled medium. `through` is the solve's exchange."""
    spheres, sun, transport, points = cloud["spheres"], cloud["sun"], cloud["transport"], cloud["points"]
    geo = graph.build(spheres, transport, sun, through)
    u, _ = graph.solve(geo, SWEEPS)
    value, slope, _ = graph.evaluate(geo, u, points, -sun)
    towards = transport * chords(points, spheres, sun)
    past = transport * chords(points, spheres, -sun)
    return dict(inputs=np.stack([towards, past, value, slope / transport], 1), truth=cloud["fluence"] - np.exp(-towards))


def traces(name: str, first_seed: int, count: int, tally_count: float, cache: Path) -> list[dict]:
    """`count` clouds with their traced fluence, or as `cache` holds it from an earlier run: the solve has no part in it."""
    clouds = cloud_set(first_seed, count)
    path = cache / f"{name}_traced_{first_seed}_{count}_{tally_count:g}.npz"
    if path.exists():
        saved = np.load(path)
        return [dict(cloud, points=saved["points"][a:b], fluence=saved["fluence"][a:b]) for cloud, a, b in zip(clouds, saved["starts"][:-1], saved["starts"][1:])]
    start = time.time()
    traced = [trace_fluence(cloud, tally_count) for cloud in clouds]
    print(f"{name}: {count} clouds of {sum(len(c['spheres']) for c in traced)} spheres, {sum(c['photons'] for c in traced):.3g} photons traced in {time.time() - start:.0f} s", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, starts=np.cumsum([0] + [len(c["points"]) for c in traced]), points=np.concatenate([c["points"] for c in traced]),
                        fluence=np.concatenate([c["fluence"] for c in traced]))
    return traced


def gather(name: str, first_seed: int, count: int, tally_count: float, cache: Path, through: bool) -> list[dict]:
    """The samples of `count` clouds, traced and solved, or read from `cache` where an earlier run left them."""
    path = cache / f"{name}_{'through' if through else 'walls'}_{first_seed}_{count}_{tally_count:g}.npz"
    if path.exists():
        saved = np.load(path)
        starts = saved["starts"]
        return [dict(inputs=saved["inputs"][a:b], truth=saved["truth"][a:b]) for a, b in zip(starts[:-1], starts[1:])]
    traced = traces(name, first_seed, count, tally_count, cache)
    start = time.time()
    with get_context("spawn").Pool(min(count, 16)) as pool:
        clouds = pool.map(partial(samples, through), traced)
    print(f"{name}: solved in {time.time() - start:.0f} s", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, starts=np.cumsum([0] + [len(c["truth"]) for c in clouds]), inputs=np.concatenate([c["inputs"] for c in clouds]),
                        truth=np.concatenate([c["truth"] for c in clouds]))
    return clouds


class Reads:
    """Where the table's quadrilinear read takes samples' values from: per sample, its 16 nodes and their weights."""

    def __init__(self, inputs: np.ndarray, device: torch.device):
        x = torch.as_tensor(inputs, dtype=torch.float64, device=device)
        unit = torch.stack([1.0 - torch.exp(-x[:, 0] / DEPTH_SCALE), 1.0 - torch.exp(-x[:, 1] / DEPTH_SCALE), (x[:, 2] / VALUE_MAX).clamp(0.0, 1.0),
                            0.5 + 0.5 * torch.tanh(x[:, 3] / SLOPE_SCALE)], 1)
        node = unit * (NODES - 1)
        first = node.floor().clamp(0, NODES - 2)
        within = node - first
        self.index = torch.zeros(len(x), 16, dtype=torch.long, device=device)
        self.weight = torch.ones(len(x), 16, dtype=torch.float64, device=device)
        for corner in range(16):
            for axis in range(4):
                up = corner >> axis & 1
                self.index[:, corner] = self.index[:, corner] * NODES + first[:, axis].long() + up
                self.weight[:, corner] *= within[:, axis] if up else 1.0 - within[:, axis]

    def read(self, table: torch.Tensor) -> torch.Tensor:
        return (table.reshape(-1)[self.index] * self.weight).sum(1)

    def spread(self, values: torch.Tensor) -> torch.Tensor:
        return torch.zeros(NODES**4, dtype=torch.float64, device=values.device).index_add_(0, self.index.reshape(-1), (self.weight * values[:, None]).reshape(-1))


def fit(reads: Reads, target: torch.Tensor, smoothness: float, iterations: int = 400) -> torch.Tensor:
    """The table that minimises the mean squared difference between its reads and `target`, plus `smoothness` times the
    mean squared difference between neighbouring nodes: by conjugate gradients on the normal equations."""
    differences = 4 * NODES**3 * (NODES - 1)

    def normal(table: torch.Tensor) -> torch.Tensor:
        grid = table.reshape((NODES,) * 4)
        rough = torch.zeros_like(grid)
        for axis in range(4):
            step = grid.diff(dim=axis)
            rough.narrow(axis, 1, NODES - 1).add_(step)
            rough.narrow(axis, 0, NODES - 1).sub_(step)
        return reads.spread(reads.read(table)) / len(target) + smoothness / differences * rough.reshape(-1)

    table = torch.zeros(NODES**4, dtype=torch.float64, device=target.device)
    residual = reads.spread(target) / len(target)
    direction = residual.clone()
    square = residual @ residual
    for _ in range(iterations):
        image = normal(direction)
        step = square / (direction @ image)
        table += step * direction
        residual -= step * image
        square, previous = residual @ residual, square
        direction = residual + square / previous * direction
    return table.reshape((NODES,) * 4)


def error(clouds: list[dict], table: torch.Tensor | None, device: torch.device) -> float:
    """The mean over `clouds` of the absolute difference between the corrected value and the truth, over the truth's
    sum, in percent; without a table, of the solve's value alone."""
    errors = []
    for cloud in clouds:
        value = torch.as_tensor(cloud["inputs"][:, 2], dtype=torch.float64, device=device)
        truth = torch.as_tensor(cloud["truth"], dtype=torch.float64, device=device)
        if table is not None:
            value = (value + Reads(cloud["inputs"], device).read(table)).clamp(min=0.0)
        errors.append(100.0 * float((value - truth).abs().sum() / truth.sum()))
    return float(np.mean(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exchange", choices=("through", "walls"), required=True, help="the config's graph_exchange the table is for")
    parser.add_argument("--clouds", type=int, nargs=3, default=(32, 8, 8), metavar=("FIT", "HELD_OUT", "TEST"))
    parser.add_argument("--tally", type=float, default=32000.0, help="photons counted in a cell of unit fluence")
    parser.add_argument("--cache", type=Path, default=Path("cache/sphere_graph"))
    args = parser.parse_args()
    ti.init(arch=ti.cuda, device_memory_GB=2.0, random_seed=0)
    device = torch.device("cuda")

    fitted, held_out, test = (gather(name, first_seed, count, args.tally, args.cache, args.exchange == "through")
                              for name, first_seed, count in zip(("fit", "held_out", "test"), (1000, 2000, 3000), args.clouds))

    def stack(clouds: list[dict]) -> tuple[Reads, torch.Tensor]:
        inputs = np.concatenate([c["inputs"] for c in clouds])
        return Reads(inputs, device), torch.as_tensor(np.concatenate([c["truth"] for c in clouds]) - inputs[:, 2], dtype=torch.float64, device=device)

    reads, target = stack(fitted)
    print(f"{len(target)} samples from {len(fitted)} clouds")
    scores = {smoothness: error(held_out, fit(reads, target, smoothness), device) for smoothness in np.logspace(-6.0, 3.0, 19)}
    for smoothness, score in scores.items():
        print(f"smoothness {smoothness:.1e}: held-out clouds {score:.2f}%")
    table = fit(*stack(fitted + held_out), min(scores, key=scores.get))

    print(f"test clouds: the solve alone {error(test, None, device):.2f}%, with the table {error(test, table, device):.2f}%")
    if args.out.exists():
        before = torch.as_tensor(np.frombuffer(args.out.read_bytes(), "<f2").astype(np.float64).reshape((NODES,) * 4), device=device).permute(3, 2, 1, 0)
        print(f"test clouds: with the table {args.out} held before {error(test, before, device):.2f}%")
    args.out.write_bytes(table.permute(3, 2, 1, 0).cpu().numpy().astype("<f2").tobytes())


if __name__ == "__main__":
    main()
