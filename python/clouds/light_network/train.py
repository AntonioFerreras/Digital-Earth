"""Fits a network to the clouds' light from the bench's samples (samples.py, pack.py): the sun's fluence or the
sky's at a point from what is read of the cloud about it, a set of reads per variant, so that the sets can be told
apart by how well each serves scenes held out of the fit.

The sun's network gives the log of the whole fluence per unit irradiance, the beam with all that scatters; the sky's the
log of each colour's fluence over that of the bare sky, the sky's radiance summed over every direction. Every read is
dimensionless, lengths in transport mean free paths, so that a cloud twice the size at half the extinction reads the
same.

The paths' light is noisy, a quarter of the sun's fluence at a shaded point, and the loss is the squared error over the
network's own value squared, whose minimum is the paths' mean whatever their noise (Mueller et al. 2021's relative
loss). The errors printed are the absolute error over the truth's sum, with what the noise alone would leave beside it.

Run: python train.py --light sun --reads base,depths --train 'data/train_*.npz' --hold 'data/held_*.npz' --out sun.pt
"""

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import samples as S

REC709 = np.array([0.2126, 0.7152, 0.0722])
RADII = np.array(S.RADII)
# The reads' sets by name, and which of a sample's packed reads each takes.
DEPTHS = S.DEPTHS.start - S.HEAD, S.DEPTHS.stop - S.HEAD
TAPS = S.TAPS.start - S.HEAD, S.TAPS.stop - S.HEAD
SUN_TAPS = S.SUN_TAPS.start - S.HEAD, S.SUN_TAPS.stop - S.HEAD
SPHERES = S.SPHERES.start - S.HEAD, S.SPHERES.stop - S.HEAD


def signed_log(x):
    return torch.sign(x) * torch.log1p(x.abs())


class Scenes:
    """Scenes' samples together on the device, with each sample's scene's own numbers."""

    def __init__(self, paths, device):
        parts = {name: [] for name in ("head", "reads", "sun", "sun_noise", "sky", "bare", "cos_zenith", "under", "scene")}
        self.names = []
        for index, path in enumerate(sorted(paths)):
            f = np.load(path)
            count = len(f["head"])
            if count == 0:
                continue
            sun = f["sun_direction"]
            bare = math.sqrt(4.0 * math.pi) * f["sky_harmonics"][0]
            parts["head"].append(torch.tensor(f["head"]))
            parts["reads"].append(torch.tensor(f["reads"]))
            # The whole fluence: pack.py's is less the beam through the rescaled medium.
            share = 1.0 - S.common.droplet_mean_cosine()
            towards = f["head"][:, 6].astype(np.float64)
            parts["sun"].append(torch.tensor(f["sun"] + np.exp(-share * towards), dtype=torch.float32))
            parts["sun_noise"].append(torch.tensor(f["sun_noise"]))
            parts["sky"].append(torch.tensor(f["sky"]))
            parts["bare"].append(torch.tensor(bare, dtype=torch.float32).expand(count, 3))
            parts["cos_zenith"].append(torch.full((count,), float(sun[1])))
            under = np.array([sun[0], sun[2]]) / max(math.hypot(sun[0], sun[2]), 1e-9)
            parts["under"].append(torch.tensor(under, dtype=torch.float32).expand(count, 2))
            parts["scene"].append(torch.full((count,), len(self.names), dtype=torch.long))
            self.names.append(Path(path).stem)
        for name, values in parts.items():
            setattr(self, name, torch.cat(values).to(device))
        self.share = share
        self.count = len(self.head)

    def reads_of(self, sets, rows):
        """The network's inputs of the samples `rows`, the named sets side by side: (rows, inputs)."""
        head = self.head[rows]
        reads = self.reads[rows].float()
        transport = head[:, 14:15]
        out = []
        for name in sets:
            if name == "base":
                out += [torch.log1p(self.share * head[:, 6:8]), head[:, 4:5], self.cos_zenith[rows, None], torch.log1p(head[:, 13:14] * transport)]
            elif name == "nosun":
                out += [head[:, 4:5], self.cos_zenith[rows, None], torch.log1p(head[:, 13:14] * transport)]
            elif name in ("depths", "depths14", "whole", "whole14", "whole6"):
                depths = reads[:, DEPTHS[0] : DEPTHS[1]].reshape(-1, S.DIRECTIONS, len(RADII) + 1)
                kept = self.kept_directions(name)
                if name.startswith("depths"):
                    edges = torch.tensor(np.concatenate([[0.0], RADII]), device=reads.device, dtype=torch.float32)
                    between = torch.cat([depths[:, :, :1], depths[:, :, 1 : len(RADII)] - depths[:, :, : len(RADII) - 1]], 2) / (edges[1:] - edges[:-1])
                    out.append(between[:, kept].flatten(1))
                out.append(torch.log1p(depths[:, kept, len(RADII)]))
            elif name in ("taps", "taps14"):
                taps = reads[:, TAPS[0] : TAPS[1]].reshape(-1, S.DIRECTIONS, len(RADII))
                out.append(taps[:, self.kept_directions(name)].flatten(1))
            elif name in ("inscatter", "inscatters"):
                # Per direction of the sun's taps, the sun's light that scatters once in the rescaled medium towards the
                # point: each stretch between the radii lit as its far end is, faded by the cloud between; `inscatters`
                # also fades it at lower rates, as light that has scattered more fades.
                kept = self.kept_directions("14")
                depths = reads[:, DEPTHS[0] : DEPTHS[1]].reshape(-1, S.DIRECTIONS, len(RADII) + 1)[:, kept, : len(RADII)]
                lit = torch.exp(-self.share * reads[:, SUN_TAPS[0] : SUN_TAPS[1]].reshape(-1, S.SUN_DIRECTIONS, len(RADII)))
                for rate in (1.0, 0.5, 0.25, 0.125) if name == "inscatters" else (1.0,):
                    through = torch.exp(-rate * depths)
                    before = torch.cat([torch.ones_like(through[:, :, :1]), through[:, :, :-1]], 2)
                    out.append(((before - through).clamp_min(0.0) * lit).sum(2).sqrt())
            elif name == "ways":
                # As the shader made them, so that the bench's own reads are the network's.
                out.append(reads[:, S.INPUTS.start - S.HEAD : S.INPUTS.stop - S.HEAD])
            elif name == "ways_depths":
                out.append(reads[:, S.INPUTS.start - S.HEAD : S.INPUTS.start - S.HEAD + S.NETWORK_OWN + S.DIRECTIONS])
            elif name == "walked":
                out.append(reads[:, S.WALKED.start - S.HEAD : S.WALKED.stop - S.HEAD])
            elif name in ("ways14", "walked14"):
                # The axes and the cube's diagonals alone, for what the twelve other directions are worth.
                whole = S.INPUTS if name == "ways14" else S.WALKED
                inputs = reads[:, whole.start - S.HEAD : whole.stop - S.HEAD]
                kept = torch.tensor(self.kept_directions("14"), device=reads.device)
                own = S.NETWORK_OWN
                out.append(torch.cat([inputs[:, :own], inputs[:, own : own + S.DIRECTIONS][:, kept], inputs[:, own + S.DIRECTIONS :][:, kept]], 1))
            elif name in ("walked_d_ways_i", "ways_d_walked_i"):
                # A point's own reads and one set's depths with the other's light, to tell which of the two the ways lose.
                ways = reads[:, S.INPUTS.start - S.HEAD : S.INPUTS.stop - S.HEAD]
                walked = reads[:, S.WALKED.start - S.HEAD : S.WALKED.stop - S.HEAD]
                first, second = (walked, ways) if name == "walked_d_ways_i" else (ways, walked)
                split = S.NETWORK_OWN + S.DIRECTIONS
                out.append(torch.cat([first[:, :split], second[:, split:]], 1))
            elif name == "walked_depths":
                out.append(reads[:, S.WALKED.start - S.HEAD : S.WALKED.start - S.HEAD + S.NETWORK_OWN + S.DIRECTIONS])
            elif name == "suntaps":
                out.append(torch.log1p(self.share * reads[:, SUN_TAPS[0] : SUN_TAPS[1]]))
            elif name == "spheres":
                s = reads[:, SPHERES[0] : SPHERES[1]]
                under = self.under[rows]
                turn = lambda v: torch.stack([v[:, 0] * under[:, 0] + v[:, 2] * under[:, 1], v[:, 1], v[:, 2] * under[:, 0] - v[:, 0] * under[:, 1]], 1)
                listed = (s[:, 0:1] < 1e3).float()
                gap = torch.where(s[:, 0:1] < 1e3, s[:, 0:1] * transport, torch.full_like(transport, 8.0))
                second = torch.where(s[:, 7:8] < 1e3, s[:, 7:8] * transport, torch.full_like(transport, 8.0))
                out += [
                    signed_log(gap), listed, torch.log1p(s[:, 1:2] * transport), turn(s[:, 2:5]), s[:, 5:7] * transport, signed_log(second),
                    s[:, 8:9].clamp(max=4.0) / 4.0, torch.log1p(s[:, 9:10] * transport), torch.log1p(s[:, 10:11] * transport), s[:, 12:13] / 4.0,
                    turn(s[:, 14:17]) / s[:, 17:18].clamp(min=1e-3), torch.log1p(s[:, 17:18] * transport),
                ]
            else:
                raise ValueError(name)
        return torch.cat(out, 1)

    @staticmethod
    def kept_directions(name):
        _, diagonal_or_axis = S.directions()
        if name.endswith("14"):
            return np.flatnonzero(diagonal_or_axis)
        if name.endswith("6"):
            offsets, _ = S.directions()
            return np.flatnonzero(np.abs(offsets).max(1) > 0.99)
        return np.arange(S.DIRECTIONS)

    def truth(self, light, rows):
        """What the network's outputs' exponentials are fitted to: (rows, outputs)."""
        sun, sky = self.sun[rows, None], self.sky[rows] / self.bare[rows]
        return sun if light == "sun" else sky if light == "sky" else torch.cat([sun, sky], 1)


def turned(inputs, symmetry, device):
    """The shader's inputs, (rows, S.NETWORK_INPUTS), as the same clouds give them in a frame turned or mirrored by
    `symmetry`, one of S.symmetries(): the light there is the same, so every sample is eight."""
    permutation, matrix = symmetry
    own = S.NETWORK_OWN
    into = torch.tensor(np.argsort(permutation), device=device)
    sun = inputs[:, 5:7] @ torch.tensor(matrix.T, dtype=inputs.dtype, device=device)
    return torch.cat([inputs[:, :5], sun, inputs[:, own : own + S.DIRECTIONS][:, into], inputs[:, own + S.DIRECTIONS :][:, into]], 1)


class Network(torch.nn.Module):
    def __init__(self, inputs, width, layers, outputs):
        super().__init__()
        sizes = [inputs] + [width] * layers
        self.hidden = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.last = torch.nn.Linear(width, outputs)
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))

    def forward(self, x):
        x = (x - self.mean) * self.scale
        for layer in self.hidden:
            x = torch.nn.functional.relu(layer(x))
        return self.last(x)


def scores(prediction, truth, noise):
    """The absolute error over the truth's sum, what the noise alone leaves of it, and the mean of log2 of the ratio
    where the truth is well above its noise."""
    error = (prediction - truth).abs().sum() / truth.sum()
    floor = math.sqrt(2.0 / math.pi) * noise.sum() / truth.sum() if noise is not None else 0.0
    sure = truth > 4.0 * noise if noise is not None else truth > 0
    log_error = torch.log2(prediction[sure].clamp_min(1e-9) / truth[sure].clamp_min(1e-9))
    return float(error), float(floor), float(log_error.abs().mean()), float(log_error.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--light", choices=("sun", "sky", "both"), required=True, help="both: one network, as the bench runs it")
    parser.add_argument("--reads", required=True, help="the reads' sets, by commas")
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--hold", nargs="+", default=[])
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--decay", type=float, default=0.0, help="the weights' decay")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    sets = args.reads.split(",")
    expand = lambda patterns: [p for pattern in patterns for p in glob.glob(pattern)]
    train = Scenes(expand(args.train), device)
    held = Scenes(expand(args.hold), device) if args.hold else None
    every = torch.arange(train.count, device=device)
    probe = train.reads_of(sets, every[:: max(train.count // 200_000, 1)])
    outputs = {"sun": 1, "sky": 3, "both": 4}[args.light]
    network = Network(probe.shape[1], args.width, args.layers, outputs).to(device)
    network.mean.copy_(probe.mean(0))
    network.scale.copy_(1.0 / probe.std(0).clamp_min(1e-3))
    optimizer = torch.optim.AdamW(network.parameters(), 2e-3, weight_decay=args.decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=args.steps, pct_start=0.05)
    start = time.time()
    symmetries = S.symmetries()
    whole = sets in (["ways"], ["walked"])
    for step in range(args.steps):
        rows = torch.randint(0, train.count, (args.batch,), device=device)
        reads = train.reads_of(sets, rows)
        if whole:
            reads = turned(reads, symmetries[step % len(symmetries)], device)
        prediction = torch.exp(network(reads).clamp(-12.0, 6.0))
        truth = train.truth(args.light, rows)
        loss = ((prediction - truth) ** 2 / (prediction.detach() ** 2 + 1e-4)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    seconds = time.time() - start

    weights = sum(p.numel() for p in network.parameters())
    report = {"light": args.light, "reads": sets, "inputs": probe.shape[1], "weights": weights, "seconds": round(seconds), "scenes": {}}
    with torch.no_grad():
        for label, scenes in (("train", train), ("held", held)):
            if scenes is None:
                continue
            rows = torch.arange(scenes.count, device=device)
            prediction = torch.cat([torch.exp(network(scenes.reads_of(sets, part)).clamp(-12.0, 6.0)) for part in rows.split(65536)])
            truth = scenes.truth(args.light, rows)
            luminance = torch.tensor(REC709, device=device, dtype=torch.float32)
            lights = []
            if args.light != "sky":
                beam = torch.exp(-scenes.share * scenes.head[:, 6])
                lights.append(("sun", prediction[:, 0], scenes.sun[rows], scenes.head[:, 8] + beam, scenes.sun_noise))
            if args.light != "sun":
                lights.append(("sky", (prediction[:, -3:] * scenes.bare) @ luminance, scenes.sky @ luminance, scenes.head[:, 9:12] @ luminance, None))
            groups = [("all", torch.ones(scenes.count, dtype=torch.bool, device=device))]
            if label == "held":
                groups += [(name, scenes.scene == k) for k, name in enumerate(scenes.names)]
            for light, predicted, true, own, noise in lights:
                for name, rows_of in groups:
                    net = scores(predicted[rows_of], true[rows_of], noise[rows_of] if noise is not None else None)
                    sphere = scores(own[rows_of], true[rows_of], noise[rows_of] if noise is not None else None)
                    report["scenes"][f"{label} {light} {name}"] = {"network": [round(v, 4) for v in net], "sphere light": [round(v, 4) for v in sphere]}
    line = lambda r: f"{r[0]:.3f} (noise {r[1]:.3f}; log2 {r[2]:.3f}, {r[3]:+.3f})"
    print(f"{args.light} {args.reads}: {probe.shape[1]} inputs, {weights} weights, {seconds:.0f} s")
    for name, r in report["scenes"].items():
        print(f"  {name:28s} network {line(r['network'])} | sphere light {line(r['sphere light'])}")
    if args.out:
        torch.save({"state": network.state_dict(), "sets": sets, "light": args.light, "width": args.width, "layers": args.layers, "report": report}, args.out)
        Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
