"""mrpnn.py slang OUT.slang | pack FILE.elns ... | train OLD_DIR READS_DIR OUT.pt [--steps N] | score WEIGHTS.pt FILE.elns ...

MRPNN (Hu et al. 2023, "Deep Real-time Volumetric Rendering Using Multi-feature Fusion") as its released kernel runs it
(core/radiancePredict.cu, core/vector.cu and core/volume.cu of github.com/What-a-stupid-username/MRPNN), fitted as the
paper fits it to the bench's samples: the sun's light a point scatters towards the view past its single scatter, which
is what MRPNN gives too. Its stencil's unit is a voxel of its volume; here a voxel of the first cascade's bricks.

    slang  the stencil's taps for shaders/clouds/mrpnn.slang
    pack   each file's points and their stencils as FILE.npz, in half floats, and the .elns removed
    train  from samples' npz in OLD_DIR and the same points' stencils in READS_DIR
    score  a file's light by the network beside its traced light"""

import argparse
import glob
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

import samples as S

# The kernel's unit points per layer (core/vector.cu's Spn0 to Spn4, on the unit sphere but for the first, the point
# itself, and SpVn5 to SpVn7, inside it), in a frame whose x is the view.
UNIT_POINTS = (
    # Spn0
    (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.666667, -0.549602, 0.503481), (0.333333, 0.082426, -0.939199),
    (0.0, 0.608439, 0.793601), (-0.333333, -0.928397, -0.16422), (-0.666667, 0.628898, -0.400053), (-1.0, 0.0, 0.0),
    # Spn1
    (0.0, 1.0, 0.0), (-0.516051, 0.714286, 0.472745), (0.07899, 0.428571, -0.900048), (0.602198, 0.142857, 0.785461),
    (-0.974614, -0.142857, -0.172395), (0.76234, -0.428571, -0.484938), (-0.181685, -0.714286, 0.67586), (0.0, -1.0, 0.0),
    # Spn2
    (0.0, 0.0, 1.0), (0.336994, -0.367864, 0.866667), (-0.677266, 0.059438, 0.733333), (0.634881, 0.486751, 0.6),
    (-0.154052, -0.870913, 0.466667), (-0.506032, 0.7955, 0.333333), (0.946204, -0.254359, 0.2), (-0.885474, -0.459882, 0.066667),
    (0.342275, 0.937232, -0.066667), (0.373847, -0.90567, -0.2), (-0.853934, 0.399606, -0.333333), (0.843895, 0.264697, -0.466667),
    (-0.401126, -0.692169, -0.6), (-0.145981, 0.664012, -0.733333), (0.408121, -0.286925, -0.866667), (0.0, 0.0, -1.0),
    # Spn3
    (0.628945, 0.674911, -0.385907), (0.418351, 0.439884, -0.79466), (0.926019, 0.329212, 0.184683), (-0.22597, 0.925107, -0.305147),
    (0.672535, -0.317517, -0.66849), (0.324828, 0.606254, 0.725908), (-0.47063, 0.2513, -0.845787), (0.815736, -0.533206, 0.224201),
    (-0.575729, 0.689246, 0.439859), (-0.112624, -0.630502, -0.767974), (0.276062, -0.215587, 0.936649), (-0.977336, 0.119351, -0.174841),
    (0.122688, -0.992256, 0.019382), (-0.562275, -0.092724, 0.821736), (-0.747574, -0.653927, -0.116242), (-0.628945, -0.674911, 0.385907),
    # Spn4
    (-0.513486, -0.802627, -0.303516), (-0.329417, -0.93022, 0.161785), (-0.113287, -0.521353, -0.845788), (-0.950328, -0.222046, 0.218111),
    (0.464981, -0.885166, 0.016571), (-0.521976, 0.22931, -0.821558), (-0.345623, -0.356336, 0.868084), (0.70186, -0.28526, -0.652701),
    (-0.803928, 0.594684, 0.007127), (0.593662, -0.39561, 0.700755), (0.266437, 0.545373, -0.794719), (-0.335359, 0.492208, 0.803284),
    (0.994251, 0.088891, 0.059699), (-0.041402, 0.990302, -0.132615), (0.469425, 0.505778, 0.723761), (0.513486, 0.802627, 0.303516),
    # SpVn5
    (0.382081, 0.918886, -0.098303), (0.65097, 0.595892, 0.470267), (0.550136, -0.754869, 0.357104), (-0.18162, -0.226392, 0.31511),
    (0.896833, 0.419476, -0.138502), (-0.846077, 0.475248, 0.241414), (-0.118985, -0.729624, -0.673418), (-0.202309, 0.321186, -0.001336),
    (-0.387992, 0.920914, 0.037136), (-0.651299, -0.241163, -0.719479), (-0.226884, 0.258907, -0.938876), (0.217251, 0.314177, 0.91923),
    (0.823361, -0.030952, 0.566674), (-0.64836, -0.662882, 0.374455), (0.292507, 0.33544, -0.49124), (-0.256196, -0.179743, 0.949766),
    (0.353981, -0.354754, 0.865359), (0.543675, -0.709539, -0.448299), (0.248602, -0.236637, -0.93925), (-0.072767, -0.771426, 0.632144),
    (0.376908, 0.055425, 0.107197), (-0.152183, 0.82061, -0.550854), (-0.762858, 0.434625, -0.478684), (-0.604668, -0.753714, -0.257473),
    (0.800153, -0.074823, -0.59511), (0.047339, 0.850153, 0.524403), (-0.78931, -0.083667, 0.608267), (-0.43587, 0.459988, 0.773575),
    (0.940615, -0.339424, -0.005972), (-0.939158, -0.149618, -0.079873), (0.017382, -0.945689, -0.03444), (-0.045413, -0.211751, -0.306299),
    # SpVn6
    (-0.727243, -0.193675, 0.567283), (-0.295083, -0.828711, 0.475567), (-0.995703, -0.076032, -0.052861), (0.406178, 0.627644, 0.664141),
    (0.453177, -0.018639, 0.891226), (0.034613, 0.066587, 0.389293), (-0.211494, 0.858032, 0.468029), (-0.805961, 0.499459, 0.317753),
    (-0.711991, -0.228635, -0.654137), (0.720579, 0.535021, -0.441042), (0.373046, -0.669333, 0.642518), (0.683159, -0.730082, 0.016564),
    (-0.386891, 0.323358, 0.863571), (0.948147, -0.13471, -0.287874), (-0.129105, 0.402723, -0.050831), (0.437607, -0.645013, -0.626465),
    (0.876379, -0.234138, 0.42088), (0.881941, 0.419503, 0.214937), (-0.295534, -0.76304, -0.57483), (0.201295, -0.357166, 0.034116),
    (0.090924, -0.992554, -0.081048), (-0.329153, -0.1435, -0.075175), (0.110731, 0.736193, -0.667652), (0.527626, 0.02513, -0.849105),
    (-0.721017, -0.690451, -0.05841), (-0.161251, -0.320616, 0.933383), (-0.046937, -0.277278, -0.959643), (0.34441, 0.93862, 0.019314),
    (0.127436, 0.018955, -0.397832), (-0.793211, 0.46429, -0.394019), (-0.358985, 0.309343, -0.880589), (-0.337826, 0.918535, -0.205349),
    # SpVn7
    (-0.41046, -0.591758, -0.69379), (0.345327, 0.801148, 0.488785), (-0.331667, -0.940133, -0.075232), (-0.862656, -0.487171, -0.126874),
    (0.369731, 0.254916, 0.01469), (-0.744325, 0.659225, 0.106789), (-0.053761, -0.828511, 0.557386), (-0.125478, -0.24073, 0.962237),
    (0.06213, -0.197417, -0.351812), (-0.657577, -0.492287, 0.570303), (0.353328, 0.715205, -0.60279), (-0.383008, -0.04704, 0.228408),
    (0.816554, -0.436954, -0.37724), (0.557326, -0.800918, 0.218903), (-0.818517, 0.251103, -0.505864), (0.829851, 0.427577, 0.358505),
    (-0.19464, 0.403027, -0.118038), (0.177782, -0.232706, 0.295433), (-0.253527, 0.06837, -0.947231), (0.017371, 0.305274, 0.491131),
    (0.934119, -0.225524, 0.276239), (-0.26085, 0.72373, -0.638884), (0.26424, -0.861446, -0.433692), (-0.555007, 0.258905, 0.790529),
    (0.597648, 0.800227, -0.049532), (0.510981, 0.224669, 0.829338), (-0.250464, 0.888485, 0.384352), (0.513797, -0.376265, 0.770998),
    (0.539898, 0.053152, -0.840034), (0.947216, 0.229984, -0.223358), (-0.966975, 0.104162, 0.232617), (0.02157, 0.986682, -0.159492),
)
# Per layer about the point (core/vector.cu's `GetSamples23_`): its taps, the mip of the density they read, and their
# points' radius in voxels.
LOW_LAYERS = ((8, 0, 1.0), (8, 1, 2.5 * 0.92), (16, 2, 5.5 * 0.84), (16, 3, 11.5 * 0.76), (16, 4, 23.5 * 0.68), (32, 5, 47.5 * 0.6), (32, 6, 95.5 * 0.6), (32, 7, 191.5 * 0.6))
# Per layer along the line to the light: its mip, its first tap's distance in voxels and the step to the next.
RAY_LAYERS = ((0, 1.0, 1.0), (1, 9.5, 2.0), (2, 26.5, 4.0), (3, 60.5, 8.0))
RAY_TAPS = 8
LOW_TAPS = sum(layer[0] for layer in LOW_LAYERS)
TAPS = LOW_TAPS + RAY_TAPS * len(RAY_LAYERS)
assert TAPS == S.MRPNN_TAPS and len(UNIT_POINTS) == LOW_TAPS


def taps():
    """Per tap: its offset in voxels (about the point in the frame of the view, or along x towards the light), the mip
    it reads, and the radius of its layer or its distance along the line: (TAPS, 3), (TAPS,), (TAPS,)."""
    offsets, mips, radii = [], [], []
    at = 0
    for count, mip, radius in LOW_LAYERS:
        offsets += [[radius * c for c in point] for point in UNIT_POINTS[at : at + count]]
        mips += [mip] * count
        radii += [radius] * count
        at += count
    for mip, first, step in RAY_LAYERS:
        for i in range(RAY_TAPS):
            offsets.append([first + step * i, 0.0, 0.0])
            mips.append(mip)
            radii.append(first + step * i)
    return np.array(offsets), np.array(mips), np.array(radii)


def write_slang(path):
    offsets, mips, _ = taps()
    rows = "\n".join(f"    float4({x:.6f}, {y:.6f}, {z:.6f}, {mip:.1f})," for (x, y, z), mip in zip(offsets, mips))
    Path(path).write_text(
        "// Written by python/clouds/light_network/mrpnn.py slang: MRPNN's taps, each its offset in voxels and\n"
        "// the mip it reads; the first MRPNN_LOW_TAPS about the point in the frame of the view, the\n"
        "// rest along x towards the light.\n"
        f"public static const uint MRPNN_TAPS = {TAPS};\n"
        f"public static const uint MRPNN_LOW_TAPS = {LOW_TAPS};\n"
        f"public static const float4 MRPNN_TAP[MRPNN_TAPS] = {{\n{rows}\n}};\n"
    )


def pack(paths):
    for path in paths:
        s = S.Samples(path)
        reads = s.values[:, S.MRPNN]
        np.savez(Path(path).with_suffix(".npz"), position=s.position, frame=reads[:, :4], taps=reads[:, 4:].astype(np.float16))
        Path(path).unlink()
        print(f"{path}: {len(s.values)} samples")


import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

# The kernel's phase function is pi times one that sums to 1 over the sphere (core/vector.cu's `HenyeyGreenstein`), so
# its light is per pi of the sun's irradiance.
KERNEL_PHASE = math.pi
# core/volume.cu's table of the phase's mean over a ball: its cosines, and the points the mean is taken over.
PHASE_COSINES = 512
PHASE_POINTS = 1024
# The loss's power of the albedo (the paper's alpha); the droplets' albedo is 1.
ALBEDO_POWER = 4.0


def phase(cosine):
    """The droplets' phase past the first scatter (common.droplet_fit), per steradian."""
    g_hg, g_draine, alpha, w_draine = common.droplet_fit()
    lobe = lambda g: (1.0 - g * g) / (4.0 * math.pi * (1.0 + g * g - 2.0 * g * cosine) ** 1.5)
    draine = lobe(g_draine) * (1.0 + alpha * cosine**2) / (1.0 + alpha * (1.0 + 2.0 * g_draine**2) / 3.0)
    return (1.0 - w_draine) * lobe(g_hg) + w_draine * draine


def phase_tables(device):
    """Per tap, the kernel's phase over the ball the tap's voxel spans as the point sees it (core/volume.cu's `Fill_Hg`
    at the tap's row): by the cosine between the ball's middle and an axis, at PHASE_COSINES texel middles, the mean of
    the phase about that axis over the ball, whose middle is a unit away and whose radius half the voxel's share of
    the tap's distance. (TAPS, PHASE_COSINES); the first tap, the point itself, has none."""
    _, mips, radii = taps()
    radius = torch.tensor(0.5 * 2.0**mips / radii, dtype=torch.float64, device=device)
    generator = torch.Generator().manual_seed(0)
    ball = torch.randn(PHASE_POINTS, 3, generator=generator, dtype=torch.float64)
    ball = (ball / ball.norm(dim=1, keepdim=True) * torch.rand(PHASE_POINTS, 1, generator=generator, dtype=torch.float64) ** (1.0 / 3.0)).to(device)
    cosine = (torch.arange(PHASE_COSINES, dtype=torch.float64, device=device) + 0.5) / PHASE_COSINES * 2.0 - 1.0
    middle = torch.stack([(1.0 - cosine**2).sqrt(), torch.zeros_like(cosine), cosine], 1)
    tables = []
    for r in radius:
        points = middle[:, None, :] + r * ball[None, :, :]
        tables.append((KERNEL_PHASE * phase(points[..., 2] / points.norm(dim=2))).mean(1))
    return torch.stack(tables).float()


def table_read(tables, cosine):
    """`tables` at `cosine`, (rows, TAPS): between the texels, held at the ends."""
    at = ((cosine.clamp(-1.0, 1.0) * 0.5 + 0.5) * PHASE_COSINES - 0.5).clamp(0.0, PHASE_COSINES - 1.0)
    below = at.floor().long().clamp_max(PHASE_COSINES - 2)
    weight = at - below
    tap = torch.arange(tables.shape[0], device=tables.device).expand_as(below)
    return tables[tap, below] * (1.0 - weight) + tables[tap, below + 1] * weight


class Points:
    """Samples' stencils and the light towards their views, on the device."""

    def __init__(self, parts, device):
        """`parts`: per file, a dict of its points' `taps` (rows, 2 TAPS), `frame` (rows, 4), `view` (rows, 3), `sun`
        (3,), `extinction` per unit at the density 1, `truth` and `noise` (rows,)."""
        cat = lambda name, kind: torch.cat([torch.as_tensor(np.asarray(p[name]), dtype=kind) for p in parts]).to(device)
        self.taps = cat("taps", torch.float16)
        self.view = cat("view", torch.float32)
        self.truth = cat("truth", torch.float32)
        self.noise = cat("noise", torch.float32)
        frame = cat("frame", torch.float32)
        self.across = frame[:, :3]
        rows = [len(p["truth"]) for p in parts]
        self.sun = torch.cat([torch.tensor(p["sun"], dtype=torch.float32).expand(n, 3) for p, n in zip(parts, rows)]).to(device)
        # The kernel's density is the optical depth over four voxels (core/radiancePredict.cu: alpha density / 64 of a
        # volume 256 voxels wide).
        self.depth = 4.0 * frame[:, 3] * torch.cat([torch.full((n,), float(p["extinction"])) for p, n in zip(parts, rows)]).to(device)
        self.count = len(self.truth)
        offsets, _, _ = taps()
        unit = torch.tensor(offsets[:LOW_TAPS] / np.maximum(np.linalg.norm(offsets[:LOW_TAPS], axis=1, keepdims=True), 1e-12), dtype=torch.float32, device=device)
        self.unit = unit
        self.tables = phase_tables(device)

    def inputs(self, rows):
        """The kernel's features, (rows, 3, TAPS): the density, the sun's scaled transmittance and the phase; and its
        scalars, (rows, 3): the phase's mean cosine, the angle between the view and the light, and the albedo's
        power."""
        taps_ = self.taps[rows].float().view(len(rows), TAPS, 2)
        density = torch.log1p(self.depth[rows, None] * taps_[..., 0])
        view, sun, across = self.view[rows], self.sun[rows], self.across[rows]
        towards = (view * sun).sum(1, keepdim=True)
        # A tap's direction from the point in the frame of the view, whose third axis is `across` crossed with it.
        third = torch.linalg.cross(across, view)
        in_frame = torch.stack([towards[:, 0], (across * sun).sum(1), (third * sun).sum(1)], 1)
        to_view = torch.cat([self.unit[:, 0].expand(len(rows), LOW_TAPS), towards.expand(len(rows), TAPS - LOW_TAPS)], 1)
        to_sun = torch.cat([in_frame @ self.unit.T, torch.ones(len(rows), TAPS - LOW_TAPS, device=view.device)], 1)
        spread = torch.log1p(table_read(self.tables, to_view) * table_read(self.tables, to_sun))
        spread[:, 0] = torch.log1p(KERNEL_PHASE * phase(towards[:, 0]))
        scalars = torch.stack([torch.full_like(towards[:, 0], common.droplet_mean_cosine()), torch.acos(towards[:, 0].clamp(-1.0, 1.0)), torch.ones_like(towards[:, 0])], 1)
        return torch.stack([density, taps_[..., 1], spread], 1), scalars

    def target(self, rows):
        return torch.log1p(KERNEL_PHASE * self.truth[rows])


class Fusion(torch.nn.Module):
    """The kernel's layers over one of its two groups of taps: the three features each through its own fully connected
    layers, a layer's taps weighed by what a squeeze of all three's means and maxima over the layer excites, and added
    to what the layer before carries on: its output plus its own taps, or beside them where `joined`."""

    def __init__(self, counts, joined):
        super().__init__()
        self.counts, self.joined = counts, joined
        self.squeeze = torch.nn.ModuleList(torch.nn.Linear(8, 8, bias=False) for _ in counts)
        self.excite = torch.nn.ModuleList(torch.nn.Linear(8, 3, bias=False) for _ in counts)
        self.layers = torch.nn.ModuleList(torch.nn.ModuleList(torch.nn.Linear(n, n) for _ in range(3)) for n in counts)
        self.heads = torch.nn.ModuleList(torch.nn.Linear(counts[-1], counts[-1]) for _ in range(3))

    def forward(self, features, angles):
        """`features` (rows, 3, taps) and `angles` (rows, 2): the latents, (rows, 3, counts[-1]), and per layer the
        features' means and maxima, (rows, 6)."""
        relu = torch.nn.functional.relu
        carried, pools, at = None, [], 0
        for i, count in enumerate(self.counts):
            own = features[:, :, at : at + count]
            at += count
            pools.append(torch.cat([own.mean(2), own.amax(2)], 1))
            weights = torch.sigmoid(self.excite[i](relu(self.squeeze[i](torch.cat([pools[-1], angles], 1)))))
            x = weights[:, :, None] * own
            if carried is not None:
                x = x + carried
            out = torch.stack([relu(self.layers[i][c](x[:, c])) for c in range(3)], 1)
            carried = torch.cat([out, own], 2) if self.joined[i] else out + own
        return torch.stack([relu(self.heads[c](carried[:, c])) for c in range(3)], 1), pools


class Mrpnn(torch.nn.Module):
    """The kernel's network: the taps about the point and those along the line to the light each through `Fusion`,
    their latents weighed by a squeeze of every layer's means and maxima, then with the scalars' layer through four
    layers down to 16, six residual pairs and the last, whose output is log(1 + light / albedo^ALBEDO_POWER)."""

    LOW = ((8, 8, 16, 16, 16, 32, 32, 32), (False, True, False, False, True, False, False, False))
    RAY = ((8, 8, 8, 8), (False, False, False, False))
    PARAMETERS = 49673

    def __init__(self):
        super().__init__()
        linear = torch.nn.Linear
        self.low, self.ray = Fusion(*self.LOW), Fusion(*self.RAY)
        self.scalars = linear(3, 8)
        pooled = 6 * (len(self.LOW[0]) + len(self.RAY[0])) + 3
        self.squeeze, self.excite = linear(pooled, 16, bias=False), linear(16, 6, bias=False)
        self.merge = torch.nn.ModuleList([linear(128, 128), linear(128, 64), linear(64, 32), linear(32, 16)])
        self.pairs = torch.nn.ModuleList(torch.nn.ModuleList([linear(16, 16), linear(16, 16)]) for _ in range(6))
        self.last = linear(16, 1)
        assert sum(p.numel() for p in self.parameters()) == self.PARAMETERS

    def forward(self, features, scalars):
        relu = torch.nn.functional.relu
        low, low_pools = self.low(features[:, :, :LOW_TAPS], scalars[:, :2])
        ray, ray_pools = self.ray(features[:, :, LOW_TAPS:], scalars[:, :2])
        pools = torch.stack(low_pools + ray_pools, 1)
        pooled = torch.cat([pools[:, :, :3].flatten(1), pools[:, :, 3:].flatten(1), scalars], 1)
        weights = torch.sigmoid(self.excite(relu(self.squeeze(pooled))))
        x = torch.cat([(weights[:, :3, None] * low).flatten(1), (weights[:, 3:, None] * ray).flatten(1), relu(self.scalars(scalars))], 1)
        for layer in self.merge:
            x = relu(layer(x))
        for first, second in self.pairs:
            x = x + relu(second(relu(first(x))))
        return relu(self.last(x))[:, 0]


class AdaBound:
    """Luo et al. 2019, "Adaptive Gradient Methods with Dynamic Bound of Learning Rate": Adam whose step per parameter
    is held between bounds that close on `final_lr`. Every parameter's moments lie in one vector."""

    def __init__(self, params, lr=1e-3, final_lr=0.1, betas=(0.9, 0.999), gamma=1e-3, eps=1e-8):
        self.params = list(params)
        self.lr, self.final_lr, self.betas, self.gamma, self.eps = lr, final_lr, betas, gamma, eps
        count = sum(p.numel() for p in self.params)
        self.mean, self.square = torch.zeros(count, device=self.params[0].device), torch.zeros(count, device=self.params[0].device)
        self.steps = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        beta1, beta2 = self.betas
        grad = torch.cat([p.grad.flatten() for p in self.params])
        self.steps += 1
        self.mean.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        self.square.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        step = self.lr * math.sqrt(1.0 - beta2**self.steps) / (1.0 - beta1**self.steps)
        lower = self.final_lr * (1.0 - 1.0 / (self.gamma * self.steps + 1.0))
        upper = self.final_lr * (1.0 + 1.0 / (self.gamma * self.steps))
        change = (step / (self.square.sqrt() + self.eps)).clamp_(lower, upper) * self.mean
        at = 0
        for p in self.params:
            p.sub_(change[at : at + p.numel()].view_as(p))
            at += p.numel()


def predict(network, points, rows=None):
    """The sun's light past the single scatter per unit irradiance at `rows` of `points`."""
    rows = torch.arange(points.count, device=points.truth.device) if rows is None else rows
    with torch.no_grad():
        return torch.cat([torch.expm1(network(*points.inputs(part))) / KERNEL_PHASE for part in rows.split(65536)])


def scores(network, points):
    """The light's summed abs error over the traced light's sum, the same of the traced light's noise, and the log2 of
    the predicted sum over the traced."""
    light = predict(network, points)
    total = points.truth.sum()
    return float((light - points.truth).abs().sum() / total), float(math.sqrt(2.0 / math.pi) * points.noise.sum() / total), float(torch.log2(light.sum() / total))


def scene_part(old, reads):
    """A scene's samples from its npz as pack.py wrote it and the same points' stencils as `pack` did: those found
    again at the very same place."""
    f, r = np.load(old), np.load(reads)
    place = {p.tobytes(): i for i, p in enumerate(r["position"])}
    found = np.array([place.get(p.tobytes(), -1) for p in f["head"][:, :3]], np.int64)
    keep = found >= 0
    view = f["reads"][keep][:, S.VIEW.start - S.HEAD : S.VIEW.stop - S.HEAD].astype(np.float32)
    return dict(taps=r["taps"][found[keep]], frame=r["frame"][found[keep]], view=view, sun=f["sun_direction"], extinction=float(f["extinction_per_metre"]) * float(f["metres_per_unit"]), truth=f["view_sun"][keep], noise=f["view_sun_noise"][keep]), keep.mean()


def file_part(path):
    """A file's samples whole, as the bench wrote them with the stencil."""
    s = S.Samples(path)
    reads = s.values[:, S.MRPNN]
    return dict(taps=reads[:, 4:], frame=reads[:, :4], view=s.view, sun=s.sun_direction, extinction=s.extinction_per_metre * s.metres_per_unit, truth=s.view_sun, noise=s.view_sun_noise)


SETS = ("cu10", "cu10L", "cu10s", "cu10sL")


def load(old_dir, reads_dir, kind):
    """Per set that has any, the parts of the `kind` ("train" or "held") scenes whose stencils `reads_dir` holds."""
    out = []
    for name in SETS:
        parts, found = [], []
        for reads in sorted(glob.glob(f"{reads_dir}/{name}_{kind}_*.npz")):
            part, share = scene_part(f"{old_dir}/{os.path.basename(reads)}", reads)
            if len(part["truth"]):
                parts.append(part)
                found.append(share)
        if parts:
            print(f"{name} {kind}: {len(parts)} scenes, {np.mean(found):.4f} of their points found again", flush=True)
            out.append(parts)
    return out


def train(args):
    torch.manual_seed(args.seed)
    device = args.device
    held = [Points(parts, device) for parts in load(args.old_dir, args.reads_dir, "held")]
    points = Points([part for parts in load(args.old_dir, args.reads_dir, "train") for part in parts], device)
    network = Mrpnn().to(device)
    # The last layer's output is cut at nothing, so it starts at the targets' mean, where every point pulls on it.
    with torch.no_grad():
        network.last.bias.fill_(float(points.target(torch.arange(0, points.count, max(points.count // 50_000, 1), device=device)).mean()))
    optimizer = AdaBound(network.parameters(), args.lr, args.final_lr)
    start = time.time()
    for step in range(1, args.steps + 1):
        rows = torch.randint(0, points.count, (args.batch,), device=device)
        loss = ((network(*points.inputs(rows)) - points.target(rows)) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % args.report == 0 or step == args.steps:
            row = " | ".join("{:.3f} (noise {:.3f}, {:+.2f})".format(*scores(network, h)) for h in held)
            print(f"step {step} ({time.time() - start:.0f} s): loss {loss.item():.5f}; held out sun by set: {row}", flush=True)
            torch.save(network.state_dict(), args.out)


def score(args):
    network = Mrpnn().to("cuda")
    network.load_state_dict(torch.load(args.weights))
    for path in args.files:
        points = Points([file_part(path)], "cuda")
        print(path, "{:.3f} (noise {:.3f}, {:+.2f})".format(*scores(network, points)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("slang").add_argument("out")
    commands.add_parser("pack").add_argument("files", nargs="+")
    fit = commands.add_parser("train")
    fit.add_argument("old_dir")
    fit.add_argument("reads_dir")
    fit.add_argument("out")
    # The paper's: Adabound at 0.001 closing on 0.1, batches of 64, and its figures' 250k iterations.
    fit.add_argument("--steps", type=int, default=250_000)
    fit.add_argument("--batch", type=int, default=64)
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--final-lr", type=float, default=0.1)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--report", type=int, default=25_000)
    fit.add_argument("--device", default="cuda")
    judge = commands.add_parser("score")
    judge.add_argument("weights")
    judge.add_argument("files", nargs="+")
    args = parser.parse_args()
    if args.command == "slang":
        write_slang(args.out)
    elif args.command == "pack":
        pack(args.files)
    elif args.command == "train":
        train(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
