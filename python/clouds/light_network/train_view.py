"""Fits the view network (shaders/clouds/view_network.slang) to samples drawn where the view first collides
(`earth render --out-samples ... --samples-collide`): from a point's own reads, the view's angle to the sun and its
height, the stencil as the bench reads it, the stencil's phases, the vertical in its frame and what arrives from behind
the point along the view, the light the point scatters towards the camera past the sun's single scatter, per unit irradiance, and per node of the sky the light a
unit radiance there gives, so that any sky lights it. Writes the network as the bench reads it: the inputs' means and
scales, then every layer's weights by rows and its biases.

The loss is train.py's, the squared error over the network's own value squared: of the sun's light, and of the sky's
under each scene's own sky in each colour and under a sky drawn afresh for each point, every node's radiance uniform in
[0, 1). The scene's sky weighs the nodes as the bench will; the drawn one keeps every node right whatever lights it.
The errors printed are the absolute error over the truth's sum, the sun's beside what the paths' noise alone would
leave, and the sky's under each scene's own sky against its traced light, per held-out set.

Run: python train_view.py --train 'samples/cu5_train_*.npz' --hold 'samples/cu5_held_*.npz' 'samples/cu5L_held_*.npz'
     --out ../../../src/render/clouds/view_network.f32
"""

import argparse
import glob
import math
import os
import time

import numpy as np
import torch

import samples as S

H = S.HEAD
SHARE = 1.0 - S.common.droplet_mean_cosine()
G = S.common.droplet_mean_cosine()
STENCIL_DIRECTIONS = torch.tensor(S.stencil_directions(), dtype=torch.float32)
LUMINANCE = torch.tensor([0.2126, 0.7152, 0.0722])
# The stencil's nearest level the network reads, shaders/clouds/view_network.slang's VIEW_FIRST_LEVEL.
VIEW_FIRST_LEVEL = 3
# One past the farthest level it reads, and the level from which a tap's density and beam are squashed,
# shaders/clouds/view_network.slang's VIEW_LAST_LEVEL and STENCIL_WIDE_LEVEL.
VIEW_LAST_LEVEL = 9
STENCIL_WIDE_LEVEL = 7
# The samples hold the levels from shaders/clouds/view_network.slang's STENCIL_ANCHOR_LEVEL on in the frame of the sun
# and the vertical, which `stencil_frame` and the phases here do not describe.
# The stencil's least summed density over a level whose beams' mean is taken, shaders/clouds/view_network.slang's
# BLURRED_DENSITY_MIN.
BLURRED_DENSITY_MIN = 1e-6


# shaders/clouds/bench_frame.slang's sky nodes: the grid's heights and turns about the vertical from under the sun, and
# the angles of the sun's rings.
SKY_NODE_HEIGHT = (-1.0, -0.25, -0.05, 0.0, 0.1, 0.3, 0.6, 1.0)
SKY_NODE_TURNS = 6
SKY_SUN_DEGREES = (0.0, 3.0, 8.0, 20.0, 40.0)
SKY_GRID_NODES = (len(SKY_NODE_HEIGHT) - 2) * SKY_NODE_TURNS + 2
# The directions, spread evenly, over which a node's phase is averaged: some 1.6 degrees apart, finer than the droplets'
# forward peak.
PHASE_DIRECTIONS = 16384


def sky_node_weights(dirs, sun):
    """bench_frame.slang's `sky_node_weights` for each of `dirs` (M, 3) under `sun` (3,): (M, SKY_NODES), the weights
    that take the nodes' radiances to each direction's."""
    heights = torch.tensor(SKY_NODE_HEIGHT, device=dirs.device)
    m = len(dirs)
    height = (dirs[:, 1:2] > heights[None, 1:-1]).sum(1).clamp(max=len(SKY_NODE_HEIGHT) - 2)
    up = ((dirs[:, 1] - heights[height]) / (heights[height + 1] - heights[height])).clamp(0.0, 1.0)
    under = sun[[0, 2]] / sun[[0, 2]].norm() if bool((sun[[0, 2]] != 0).any()) else torch.tensor([1.0, 0.0], device=dirs.device)
    angle = torch.atan2(dirs[:, 0] * under[1] - dirs[:, 2] * under[0], dirs[:, 0] * under[0] + dirs[:, 2] * under[1])
    turns = torch.remainder(angle / (2.0 * math.pi), 1.0) * SKY_NODE_TURNS
    turn = turns.floor().long().clamp(max=SKY_NODE_TURNS - 1)
    on = turns - turn
    following = (turn + 1) % SKY_NODE_TURNS

    def grid(h, t):
        return torch.where(h == 0, SKY_GRID_NODES - 2, torch.where(h == len(SKY_NODE_HEIGHT) - 1, SKY_GRID_NODES - 1, (h - 1) * SKY_NODE_TURNS + t))

    weights = torch.zeros(m, S.SKY_NODES, device=dirs.device)
    rows = torch.arange(m, device=dirs.device)
    for node, weight in ((grid(height, turn), (1 - up) * (1 - on)), (grid(height, following), (1 - up) * on), (grid(height + 1, turn), up * (1 - on)), (grid(height + 1, following), up * on)):
        weights.index_put_((rows, node), weight, accumulate=True)
    degrees = torch.rad2deg(torch.acos((dirs @ sun).clamp(-1.0, 1.0)))
    rings = torch.tensor(SKY_SUN_DEGREES, device=dirs.device)
    ring = (degrees[:, None] > rings[None, 1:-1]).sum(1)
    out_of = ((degrees - rings[ring]) / (rings[ring + 1] - rings[ring])).clamp(0.0, 1.0)
    weights.index_put_((rows, SKY_GRID_NODES + ring), 1 - out_of, accumulate=True)
    last = ring + 1 >= len(SKY_SUN_DEGREES) - 1
    weights.index_put_((rows, SKY_GRID_NODES + (ring + 1).clamp(max=len(SKY_SUN_DEGREES) - 2)), torch.where(last, 0.0, out_of), accumulate=True)
    return weights


def node_phases(view, sun, kind):
    """Per point of views `view` (rows, 3) under `sun` (3,), log(1 + the droplets' phase) from each node towards the
    camera: `point`, from each grid node's direction, the sun's rings left out; `mean`, over every node's share of the
    sky, weighed as the node's radiance is spread."""
    if kind == "point":
        heights = torch.tensor(SKY_NODE_HEIGHT, device=view.device)
        under = sun[[0, 2]] / sun[[0, 2]].norm()
        dirs = []
        for h in range(1, len(SKY_NODE_HEIGHT) - 1):
            for t in range(SKY_NODE_TURNS):
                a = 2.0 * math.pi * t / SKY_NODE_TURNS
                r = math.sqrt(1.0 - SKY_NODE_HEIGHT[h] ** 2)
                c, s_ = math.cos(a), math.sin(a)
                dirs.append(torch.stack([r * (c * under[0] + s_ * under[1]), heights[h], r * (c * under[1] - s_ * under[0])]))
        dirs += [torch.tensor([0.0, -1.0, 0.0], device=view.device), torch.tensor([0.0, 1.0, 0.0], device=view.device)]
        return torch.log1p(hg(view @ torch.stack(dirs).T))
    i = torch.arange(PHASE_DIRECTIONS, device=view.device, dtype=torch.float32) + 0.5
    y = 1.0 - 2.0 * i / PHASE_DIRECTIONS
    a = i * math.pi * (3.0 - math.sqrt(5.0))
    r = (1.0 - y * y).clamp_min(0.0).sqrt()
    dirs = torch.stack([r * torch.cos(a), y, r * torch.sin(a)], 1)
    weights = sky_node_weights(dirs, sun)
    weights = weights / weights.sum(0, keepdim=True).clamp_min(1e-12)
    return torch.cat([torch.log1p(hg(part @ dirs.T) @ weights) for part in view.split(8192)])


class Points:
    """Samples' reads and the light towards their views, on the device; at most `per_scene` of a scene's."""

    def __init__(self, patterns, device, per_scene=None, first_level=0, stencils=None, onwards=None, phases=None, last_level=S.STENCIL_LEVELS):
        self.first_level = first_level
        self.levels = last_level - first_level
        # Per level read, of its densities and of its beams: the value at which a squashed tap reads a half, or 0
        # for a level read as it is (`squash_by`).
        self.squash = torch.zeros(self.levels, 2, device=device)
        paths = sorted(p for pattern in patterns for p in glob.glob(pattern))
        parts = {name: [] for name in ("reads", "onward", "sun", "view_sun", "view_noise", "view_sky", "view_transfer", "scene")}
        nodes = []
        for index, path in enumerate(paths):
            f = np.load(path)
            count = len(f["head"])
            keep = np.sort(np.random.default_rng(index).permutation(count)[:per_scene]) if per_scene else np.arange(count)
            if stencils:
                # The same points' stencil read anew, as `earth render --samples-collide` at one frame writes it;
                # a point it did not find again is NaN, and left out.
                # Where the file holds them, the point's own optical depths to the sun and past it too.
                read = np.load(os.path.join(stencils, os.path.basename(path)))
                stencil = read["pyramid"]
                own = read["own"] if "own" in read else None
                keep = keep[~np.isnan(stencil[keep]).any(1)]
            if onwards:
                # The same points' depths on along the view, read anew as the stencils are: samples written before
                # they held them.
                onward = np.load(os.path.join(onwards, os.path.basename(path)))["onward"]
                keep = keep[~np.isnan(onward[keep])]
            reads = f["reads"][keep]
            parts["onward"].append(torch.tensor(onward[keep] if onwards else reads[:, S.ONWARD.start - H], dtype=torch.float32))
            if stencils:
                reads = reads.copy()
                reads[:, S.PYRAMID.start - H : S.PYRAMID.stop - H] = stencil[keep]
                if own is not None:
                    reads[:, S.WALKED.start - H : S.WALKED.start - H + 2] = own[keep]
            parts["reads"].append(torch.tensor(reads))
            parts["sun"].append(torch.tensor(f["sun_direction"], dtype=torch.float32).expand(len(keep), 3))
            parts["view_sun"].append(torch.tensor(f["view_sun"][keep]))
            parts["view_noise"].append(torch.tensor(f["view_sun_noise"][keep]))
            parts["view_sky"].append(torch.tensor(f["view_sky"][keep]))
            parts["view_transfer"].append(torch.tensor(f["view_transfer"][keep]))
            parts["scene"].append(torch.full((len(keep),), index, dtype=torch.long))
            nodes.append(torch.tensor(f["sky_nodes"], dtype=torch.float32))
        for name, values in parts.items():
            setattr(self, name, torch.cat(values).to(device))
        # Per scene, its sky's radiance at each node, (scenes, SKY_NODES, 3).
        self.sky_nodes = torch.stack(nodes).to(device)
        self.count = len(self.reads)
        self.scenes = len(paths)
        # Per point, `node_phases` of kind `phases`, inputs after the rest.
        self.phases = None
        if phases:
            view = self.reads[:, S.VIEW.start - H : S.VIEW.stop - H].float()
            # The points lie scene by scene, and a scene may hold none.
            self.phases = torch.cat([node_phases(view[self.scene == scene], self.sun[self.scene == scene][0], phases).half() for scene in self.scene.unique_consecutive().tolist()])

    def inputs(self, rows):
        """The view network's inputs, in the shader's order: (rows, VIEW_INPUTS)."""
        reads = self.reads[rows].float()
        view = reads[:, S.VIEW.start - H : S.VIEW.stop - H]
        cos_view = (view * self.sun[rows]).sum(1, keepdim=True)
        own = reads[:, S.WALKED.start - H : S.WALKED.start - H + S.NETWORK_OWN]
        stencil = self.stencil(rows)
        # After each level's taps, their beams' mean weighed by their density: the sun's shadow blurred over the level.
        blurred = (stencil[..., 1].sum(2) / stencil[..., 0].sum(2).clamp_min(BLURRED_DENSITY_MIN)).clamp(0.0, 1.0)
        # A squashed tap reads v / (v + s): as it is far under s, and never past 1, so that a sky denser than any
        # fitted to reads little past the densest of them.
        by = self.squash[None, :, None, :]
        stencil = torch.where(by > 0.0, stencil / (stencil + by).clamp_min(1e-12), stencil)
        stencil = torch.cat([stencil.flatten(2), blurred[..., None]], 2).flatten(1)
        # In the stencil's frame the sun is y and the view lies across it along x.
        seen = torch.cat([(1.0 - cos_view**2).clamp_min(0.0).sqrt(), cos_view, torch.zeros_like(cos_view)], 1)
        directions = STENCIL_DIRECTIONS.to(reads.device)
        phase = torch.log1p(hg(directions[:, 1])[None, :] * hg(seen @ directions.T))
        axes = stencil_frame(self.sun[rows], view)
        onward = self.onward[rows, None]
        behind = torch.exp(-onward)
        inputs = [own, cos_view, view[:, 1:2], stencil, phase, axes[:, 0, 1:2], axes[:, 2, 1:2], behind, onward * behind]
        return torch.cat(inputs + ([self.phases[rows].float()] if self.phases is not None else []), 1)

    def stencil(self, rows):
        """The levels the network reads as the samples hold them: (rows, levels, STENCIL_DIRECTIONS, 2)."""
        stencil = self.reads[rows, S.PYRAMID.start - H + 2 * S.STENCIL_DIRECTIONS * self.first_level : S.PYRAMID.stop - H].float()
        return stencil.reshape(len(rows), -1, S.STENCIL_DIRECTIONS, 2)[:, : self.levels]

    def squash_by(self, rows, first):
        """`squash` for the levels from `first` on: each's taps' mean density and mean beam over `rows`."""
        by = self.stencil(rows).mean((0, 2))
        by[: max(first - self.first_level, 0)] = 0.0
        return by

    def truth(self, rows):
        return torch.cat([self.view_sun[rows, None], self.view_transfer[rows]], 1)


class ViewNetwork(torch.nn.Module):
    """A trunk from every input but the sun's sharp shadow, whose last layer gives the sky's nodes, and the sun's head:
    one more layer from the trunk's last, the point's own optical depths to the sun and past it, the sun's beam at the
    point and the beam times the depth, and the stencil, each hidden layer SiLU. The head's first input is
    log(1 + share depth), which hardly moves under a depth of 1, where towards the sun the light past the single scatter
    falls to nothing: the beam and its product with the depth, the chances that the sun's light arrives after no
    scatter and after one, tell such depths apart. The sky's light owes the sun's shadow only its blur over the glow about the sun, which the cloud
    that shades the point hides too: the depths along the sun's line would cut the shadow's edges into it, and the
    stencil's beams one by one move it as a far cloud's shadow comes and goes, so the trunk reads only each level's
    blurred beam. The last inputs are of the cloud behind the point along the view, of optical depth d: exp(-d) and
    d exp(-d), the chances that light from behind arrives after no scatter and after one, which the stencil's boxes
    do not tell: a thin edge passes on the sky behind it, and nothing where more cloud lies there."""

    # The point's own optical depths to the sun and past it, the first two inputs; the stencil follows the view's two.
    SUN_DEPTHS = 2
    SUN_ARRIVALS = 2
    ONWARD_ARRIVALS = 2
    STENCIL_AT = S.NETWORK_OWN + 2

    def __init__(self, inputs, width, layers, extras=0, sky_sun_depths=False):
        super().__init__()
        sizes = [inputs] + [width] * layers
        self.stencil = inputs - self.STENCIL_AT - S.STENCIL_DIRECTIONS - 2 - self.ONWARD_ARRIVALS - extras
        self.hidden = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.sky = torch.nn.Linear(width, S.SKY_NODES)
        self.sun_hidden = torch.nn.Linear(width + self.SUN_DEPTHS + self.SUN_ARRIVALS + self.stencil, width)
        self.sun = torch.nn.Linear(width, 1)
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        # Per input, `Points.squash` for a stencil tap's and 0 for the rest.
        self.register_buffer("squash", torch.zeros(inputs))
        self.register_buffer("arrivals_mean", torch.zeros(self.SUN_ARRIVALS))
        self.register_buffer("arrivals_scale", torch.ones(self.SUN_ARRIVALS))
        trunk = torch.ones(inputs)
        if not sky_sun_depths:
            trunk[: self.SUN_DEPTHS] = 0.0
        # Each level's values alternate density and density times the beam, then its blurred beam.
        level = 2 * S.STENCIL_DIRECTIONS + 1
        for at in range(self.STENCIL_AT, self.STENCIL_AT + self.stencil, level):
            trunk[at + 1 : at + level - 1 : 2] = 0.0
        self.register_buffer("trunk", trunk)

    @staticmethod
    def arrivals(x):
        """Of inputs yet to be scaled: the sun's beam at the point and the beam times the depth, (rows, SUN_ARRIVALS)."""
        depth = torch.expm1(x[:, :1].clamp_min(0.0)) / SHARE
        beam = torch.exp(-depth)
        return torch.cat([beam, depth * beam], 1)

    def forward(self, x):
        arrivals = (self.arrivals(x) - self.arrivals_mean) * self.arrivals_scale
        x = (x - self.mean) * self.scale
        h = torch.nn.functional.silu(torch.nn.functional.linear(x, self.hidden[0].weight * self.trunk, self.hidden[0].bias))
        for layer in self.hidden[1:]:
            h = torch.nn.functional.silu(layer(h))
        shadow = torch.cat([h, x[:, : self.SUN_DEPTHS], arrivals, x[:, self.STENCIL_AT : self.STENCIL_AT + self.stencil]], 1)
        sun = self.sun(torch.nn.functional.silu(self.sun_hidden(shadow)))
        return torch.cat([sun, self.sky(h)], 1)

    def export(self):
        """The floats the bench reads: the inputs' means, scales and squashes, every trunk layer's weights by rows and biases (the
        first's with the sun's shadow at nothing), the sky's, the sun's head's (its rows from the trunk, the two depths,
        the arrivals and the stencil; the arrivals' weights and the biases take the arrivals unscaled), and the sun's."""
        parts = [self.mean, self.scale, self.squash, (self.hidden[0].weight * self.trunk).flatten(), self.hidden[0].bias]
        for layer in self.hidden[1:]:
            parts += [layer.weight.flatten(), layer.bias]
        at = self.sun_hidden.in_features - self.stencil - self.SUN_ARRIVALS
        head = self.sun_hidden.weight.clone()
        head[:, at : at + self.SUN_ARRIVALS] *= self.arrivals_scale
        offset = head[:, at : at + self.SUN_ARRIVALS] @ self.arrivals_mean
        parts += [self.sky.weight.flatten(), self.sky.bias, head.flatten(), self.sun_hidden.bias - offset, self.sun.weight.flatten(), self.sun.bias]
        return torch.cat([part.detach().cpu() for part in parts]).numpy().astype("<f4")


def stencil_frame(sun, view):
    """shaders/clouds/view_network.slang's `stencil_frame` per row: (rows, 3 axes, 3), the axes x, the sun, and z."""
    across = view - (view * sun).sum(1, keepdim=True) * sun
    # A view along the sun's line leaves the turn about it free.
    along = (across * across).sum(1, keepdim=True) < 1e-8
    first = torch.tensor([1.0, 0.0, 0.0], device=sun.device) - sun[:, 0:1] * sun
    second = torch.tensor([0.0, 0.0, 1.0], device=sun.device) - sun[:, 2:3] * sun
    across = torch.where(along, torch.where(sun[:, 0:1].abs() < 0.9, first, second), across)
    x = across / across.norm(dim=1, keepdim=True)
    return torch.stack([x, sun, torch.cross(x, sun, dim=1)], 1)


def hg(c):
    return (1.0 - G * G) / (4.0 * math.pi * (1.0 + G * G - 2.0 * G * c).clamp_min(1e-6) ** 1.5)


def scores(network, points):
    """The sun's and the sky's absolute error over the truth's sum, the sun's noise floor, and their log2 biases."""
    with torch.no_grad():
        rows = torch.arange(points.count, device=points.reads.device)
        prediction = torch.cat([torch.exp(network(points.inputs(part)).clamp(-14.0, 6.0)) for part in rows.split(65536)])
    truth = points.truth(rows)
    luminance = LUMINANCE.to(truth.device)
    sun, true_sun = prediction[:, 0], truth[:, 0]
    nodes = points.sky_nodes @ luminance
    sky, true_sky = (prediction[:, 1:] * nodes[points.scene]).sum(1), points.view_sky @ luminance
    floor = math.sqrt(2.0 / math.pi) * points.view_noise.sum() / true_sun.sum()
    return [float(v) for v in ((sun - true_sun).abs().sum() / true_sun.sum(), floor, torch.log2(sun.sum() / true_sun.sum()), (sky - true_sky).abs().sum() / true_sky.sum(), torch.log2(sky.sum() / true_sky.sum()))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--hold", nargs="+", default=[], help="a pattern per held-out set, scored apart")
    parser.add_argument("--per-scene", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stencils", help="a directory of the samples' stencils read anew, a file per scene, which replace theirs")
    parser.add_argument("--onwards", help="a directory of the samples' optical depths on along the view read anew, a file per scene, for samples that hold none")
    parser.add_argument("--first-level", type=int, default=VIEW_FIRST_LEVEL, help="the stencil's nearest level the network reads")
    parser.add_argument("--last-level", type=int, default=VIEW_LAST_LEVEL, help="one past the stencil's farthest level the network reads")
    parser.add_argument("--squash-from", type=int, default=STENCIL_WIDE_LEVEL, help="the stencil's level from which the taps are squashed; --last-level for none")
    parser.add_argument("--node-phases", choices=("point", "mean"), help="offline only, which the bench cannot read yet: the droplets' phase from each sky node towards the camera as inputs after the rest (`node_phases`)")
    parser.add_argument("--sky-sun-depths", action="store_true", help="offline only: the trunk, and so the sky, reads the point's own optical depths to the sun and past it too")
    parser.add_argument("--out", help="the weights as the bench reads them")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    train = Points(args.train, device, args.per_scene, args.first_level, args.stencils, args.onwards, args.node_phases, args.last_level)
    helds = [Points([pattern], device, first_level=args.first_level, stencils=args.stencils, onwards=args.onwards, phases=args.node_phases, last_level=args.last_level) for pattern in args.hold]
    probed = torch.arange(0, train.count, max(train.count // 200_000, 1), device=device)
    train.squash = train.squash_by(probed, args.squash_from)
    for held in helds:
        held.squash = train.squash
    probe = train.inputs(probed)
    network = ViewNetwork(probe.shape[1], args.width, args.layers, 0 if train.phases is None else train.phases.shape[1], args.sky_sun_depths).to(device)
    network.mean.copy_(probe.mean(0))
    network.scale.copy_(1.0 / probe.std(0).clamp_min(1e-3))
    level = 2 * S.STENCIL_DIRECTIONS + 1
    for index, by in enumerate(train.squash):
        at = ViewNetwork.STENCIL_AT + index * level
        network.squash[at : at + level - 1] = by.repeat(S.STENCIL_DIRECTIONS)
    arrivals = ViewNetwork.arrivals(probe)
    network.arrivals_mean.copy_(arrivals.mean(0))
    network.arrivals_scale.copy_(1.0 / arrivals.std(0).clamp_min(1e-3))
    optimizer = torch.optim.AdamW(network.parameters(), 2e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=args.steps, pct_start=0.05)
    start = time.time()
    for _ in range(args.steps):
        rows = torch.randint(0, train.count, (args.batch,), device=device)
        prediction = torch.exp(network(train.inputs(rows)).clamp(-14.0, 6.0))
        truth = train.truth(rows)
        sun = (prediction[:, 0] - truth[:, 0]) ** 2 / (prediction[:, 0].detach() ** 2 + 1e-4)
        own = train.sky_nodes[train.scene[rows]]
        light, true_light = (prediction[:, 1:, None] * own).sum(1), (truth[:, 1:, None] * own).sum(1)
        sky = ((light - true_light) ** 2 / (light.detach() ** 2 + 1e-4)).mean(1)
        drawn = torch.rand_like(prediction[:, 1:])
        light, true_light = (prediction[:, 1:] * drawn).sum(1), (truth[:, 1:] * drawn).sum(1)
        sky = sky + (light - true_light) ** 2 / (light.detach() ** 2 + 1e-4)
        loss = (sun + sky).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    print(f"{probe.shape[1]} inputs, {train.count} points of {train.scenes} scenes, {time.time() - start:.0f} s")
    for pattern, held in zip(args.hold, helds):
        sun, floor, sun_bias, sky, sky_bias = scores(network, held)
        print(f"  {pattern}: sun {sun:.3f} (noise {floor:.3f}, log2 {sun_bias:+.3f}), sky {sky:.3f} (log2 {sky_bias:+.3f})")
    if args.out:
        values = network.export()
        values.tofile(args.out)
        print(f"{args.out}: {len(values)} floats")


if __name__ == "__main__":
    main()
