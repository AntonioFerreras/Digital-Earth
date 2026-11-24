"""Trains the stencil network for the sun's light on features.py's rays.

After Hu et al. 2023's MRPNN, which adds the sun's transmittance to Kallweit
et al. 2017's hierarchical density stencil: the stencil's reads level by level, finest
first, each into a residual block of --width that also takes the blocks' sum so far
(Kallweit et al.'s progressive feeding), then two layers to the log2 of the fluence
and, in the stencil's frame, a vector v whose v / (1 + |v|) is the flux over the
fluence, below one as no flux exceeds its fluence.

The loss is what the bench scores: per ray, the |log2| error of its light, the sun's
single scattering plus the diffuse light that modes/cloud_bench.slang's closure scatters
towards the view at each of its points, every ray and every scene counting the same.

Run: pixi run -e py python python/clouds/sun_network/train.py features_*.npz \\
         --hold features_d.npz --out network.json
"""

import argparse
import json
import math

import numpy as np
import torch

import common

# A level's reads.
STENCIL_INPUTS = 2 * common.STENCIL_POINTS
STENCIL_LEVELS = common.LEVEL_LAST - common.LEVEL_FIRST + 1
RAYS = 1024
# modes/cloud_bench.slang's MEAN_COSINE_MAX and KAPPA_ISOTROPIC.
CLOSURE_MEAN_COSINE_MAX = 0.99
CLOSURE_KAPPA_ISOTROPIC = 1e-4


class StencilNetwork(torch.nn.Module):
    """The stencil's network for the sun's light, its level's `reads` and `outputs` those
    of the sun's; or as sky.py trains it, for the sky's."""

    def __init__(self, width, reads=STENCIL_INPUTS, outputs=4):
        super().__init__()
        self.width = width
        self.enter = torch.nn.ModuleList(torch.nn.Linear(width + reads, width) for _ in range(STENCIL_LEVELS))
        self.leave = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(STENCIL_LEVELS))
        self.head = torch.nn.Linear(width, width)
        self.out = torch.nn.Linear(width, outputs)

    def forward(self, stencil):
        """`stencil` (points, levels, reads...): the outputs, for the sun's the log2
        fluence and then v along the frame's x, y and z."""
        silu = torch.nn.functional.silu
        reads = stencil.flatten(2)
        state = reads.new_zeros(len(reads), self.width)
        for k in range(STENCIL_LEVELS):
            state = state + self.leave[k](silu(self.enter[k](torch.cat([state, reads[:, k]], 1))))
        return self.out(silu(self.head(state)))

    def light(self, scene, rays):
        """The fluence and flux at the rays' points, one after another."""
        out = self(scene["stencil"][rays].flatten(0, 1).float())
        log_fluence, v = out[:, 0], out[:, 1:]
        x = scene["frame"][rays].flatten(0, 1)
        sun = scene["sun"].expand_as(x)
        v = v[:, :1] * x + v[:, 1:2] * torch.linalg.cross(sun, x) + v[:, 2:] * sun
        fluence = torch.exp2(log_fluence)
        return fluence, v / (1 + v.norm(dim=1, keepdim=True)) * fluence[:, None]


def closure(fluence, flux, towards, mean_cosine_scatter):
    """modes/cloud_bench.slang's `closure_radiance`; at its isotropic limit the lobe meets
    1 / 4 pi, which spares the branch."""
    tiny = torch.finfo(flux.dtype).tiny
    size = flux.norm(dim=1).clamp_min(tiny)
    # The truth's cells that no photon reached have neither fluence nor flux.
    mean_cosine = (mean_cosine_scatter * size / fluence.clamp_min(tiny)).clamp(-CLOSURE_MEAN_COSINE_MAX, CLOSURE_MEAN_COSINE_MAX)
    cos_theta = torch.sign(mean_cosine) * (flux * towards).sum(1) / size
    a = mean_cosine.abs()
    kappa = (a * (3 - a * a) / (1 - a * a)).clamp_min(CLOSURE_KAPPA_ISOTROPIC)
    return fluence * kappa / (2 * math.pi * -torch.expm1(-2 * kappa)) * torch.exp(kappa * (cos_theta - 1))


def load(path, device):
    f = np.load(path)
    # Rays no photon reached have no log.
    reached = (f["fluence"] + f["single"] > 0).any(axis=1)
    tensor = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)
    return {
        "sun": tensor(f["sun"]),
        "stencil": torch.tensor(np.ascontiguousarray(f["stencil"][reached]), device=device),
        "frame": tensor(f["frame"][reached]),
        "view": tensor(f["view"][reached]),
        "single": tensor(f["single"][reached]),
        "fluence": tensor(f["fluence"][reached]),
        "flux": tensor(f["flux"][reached]),
    }


def ray_error(network, scene, rays, mean_cosine_scatter):
    """The log2 of each ray's light over the truth's."""
    count, points = scene["view"][rays].shape[0], scene["single"].shape[1]
    fluence, flux = network.light(scene, rays)
    towards = -scene["view"][rays].repeat_interleave(points, 0)
    light = closure(fluence, flux, towards, mean_cosine_scatter).reshape(count, points)
    truth = closure(scene["fluence"][rays].flatten(), scene["flux"][rays].flatten(0, 1), towards, mean_cosine_scatter).reshape(count, points)
    single = scene["single"][rays]
    return torch.log2((light + single).sum(1) / (truth + single).sum(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--hold", nargs="*", default=[], help="scenes scored but not trained on")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    # The view's broad scatter, the Draine lobe, as the forward peak keeps to the view:
    # its mean cosine, the mean of its inverse distribution.
    _, _, inverse = common.droplet_phase()
    mean_cosine_scatter = float(inverse.mean())
    data = {path: load(path, device) for path in args.scenes + args.hold}
    train = [data[path] for path in args.scenes]
    network = StencilNetwork(args.width).to(device)
    optimizer = torch.optim.Adam(network.parameters(), 3e-3)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(0.75 * args.steps)], 1 / 3)
    for _ in range(args.steps):
        loss = 0.0
        for scene in train:
            rays = torch.randint(0, len(scene["view"]), (RAYS,), device=device)
            loss = loss + ray_error(network, scene, rays, mean_cosine_scatter).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        for path, scene in data.items():
            batches = torch.arange(len(scene["view"]), device=device).split(4 * RAYS)
            error = torch.cat([ray_error(network, scene, rays, mean_cosine_scatter) for rays in batches])
            held = " (held out)" if path in args.hold else ""
            print(f"{path}{held}: log2 error {error.abs().mean():.3f}, signed {error.mean():+.3f}")
    with open(args.out, "w") as f:
        json.dump({name: value.cpu().numpy().tolist() for name, value in network.state_dict().items()}, f)


if __name__ == "__main__":
    main()
