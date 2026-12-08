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
VIEW_FIRST_LEVEL = 0
# The stencil's least summed density over a level whose beams' mean is taken, shaders/clouds/view_network.slang's
# BLURRED_DENSITY_MIN.
BLURRED_DENSITY_MIN = 1e-6


class Points:
    """Samples' reads and the light towards their views, on the device; at most `per_scene` of a scene's."""

    def __init__(self, patterns, device, per_scene=None, first_level=0, stencils=None, onwards=None):
        self.first_level = first_level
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
                stencil = np.load(os.path.join(stencils, os.path.basename(path)))["pyramid"]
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

    def inputs(self, rows):
        """The view network's inputs, in the shader's order: (rows, VIEW_INPUTS)."""
        reads = self.reads[rows].float()
        view = reads[:, S.VIEW.start - H : S.VIEW.stop - H]
        cos_view = (view * self.sun[rows]).sum(1, keepdim=True)
        own = reads[:, S.WALKED.start - H : S.WALKED.start - H + S.NETWORK_OWN]
        stencil = reads[:, S.PYRAMID.start - H + 2 * S.STENCIL_DIRECTIONS * self.first_level : S.PYRAMID.stop - H]
        stencil = stencil.reshape(len(rows), -1, S.STENCIL_DIRECTIONS, 2)
        # After each level's taps, their beams' mean weighed by their density: the sun's shadow blurred over the level.
        blurred = (stencil[..., 1].sum(2) / stencil[..., 0].sum(2).clamp_min(BLURRED_DENSITY_MIN)).clamp(0.0, 1.0)
        stencil = torch.cat([stencil.flatten(2), blurred[..., None]], 2).flatten(1)
        # In the stencil's frame the sun is y and the view lies across it along x.
        seen = torch.cat([(1.0 - cos_view**2).clamp_min(0.0).sqrt(), cos_view, torch.zeros_like(cos_view)], 1)
        directions = STENCIL_DIRECTIONS.to(reads.device)
        phase = torch.log1p(hg(directions[:, 1])[None, :] * hg(seen @ directions.T))
        axes = stencil_frame(self.sun[rows], view)
        onward = self.onward[rows, None]
        behind = torch.exp(-onward)
        return torch.cat([own, cos_view, view[:, 1:2], stencil, phase, axes[:, 0, 1:2], axes[:, 2, 1:2], behind, onward * behind], 1)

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

    def __init__(self, inputs, width, layers):
        super().__init__()
        sizes = [inputs] + [width] * layers
        self.stencil = inputs - self.STENCIL_AT - S.STENCIL_DIRECTIONS - 2 - self.ONWARD_ARRIVALS
        self.hidden = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.sky = torch.nn.Linear(width, S.SKY_NODES)
        self.sun_hidden = torch.nn.Linear(width + self.SUN_DEPTHS + self.SUN_ARRIVALS + self.stencil, width)
        self.sun = torch.nn.Linear(width, 1)
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.register_buffer("arrivals_mean", torch.zeros(self.SUN_ARRIVALS))
        self.register_buffer("arrivals_scale", torch.ones(self.SUN_ARRIVALS))
        trunk = torch.ones(inputs)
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
        """The floats the bench reads: the inputs' means and scales, every trunk layer's weights by rows and biases (the
        first's with the sun's shadow at nothing), the sky's, the sun's head's (its rows from the trunk, the two depths,
        the arrivals and the stencil; the arrivals' weights and the biases take the arrivals unscaled), and the sun's."""
        parts = [self.mean, self.scale, (self.hidden[0].weight * self.trunk).flatten(), self.hidden[0].bias]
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
    parser.add_argument("--out", help="the weights as the bench reads them")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    train = Points(args.train, device, args.per_scene, args.first_level, args.stencils, args.onwards)
    helds = [Points([pattern], device, first_level=args.first_level, stencils=args.stencils, onwards=args.onwards) for pattern in args.hold]
    probe = train.inputs(torch.arange(0, train.count, max(train.count // 200_000, 1), device=device))
    network = ViewNetwork(probe.shape[1], args.width, args.layers).to(device)
    network.mean.copy_(probe.mean(0))
    network.scale.copy_(1.0 / probe.std(0).clamp_min(1e-3))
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
